# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Dispatcher boundary for the packaged A5 NoPE MLA Prolog.

Like packaged_attention, fake tracing never imports the external DSL package.
Unlike the attention kernels, Prolog mutates KV cache. Keep that mutation opaque
and explicit: functionalization must not clone/copy back the persistent cache.
MX scales cross this boundary as byte views, not E8M0 tensors (the vendor graph
entry uses the same convention). The public vendor API owns capture dispatch.
"""

import logging
from functools import cache
from importlib import import_module

import torch

MX_GROUP_SIZE = 32
KV_LORA_RANK = 512
CACHE_GROUP_SIZE = 128
PACKED_CACHE_BYTES = KV_LORA_RANK + KV_LORA_RANK // CACHE_GROUP_SIZE * 4
MQSMLA_CACHE_BYTES = KV_LORA_RANK + KV_LORA_RANK // MX_GROUP_SIZE * 2
MQSMLA_SCALE_REPEATS = CACHE_GROUP_SIZE // MX_GROUP_SIZE


LEGACY_DSL_OP_MODULE = "ops.quant_mla_prolog"
WEEKLY_DSL_OP_MODULE = "cann_ops_transformer.ops.attention.quant_mla_prolog.quant_mla_prolog"
WEEKLY_MODE_ENUMS = (
    ("w_qr_quant_mode", "WQrQuantMode"),
    ("qkv_quant_mode", "QkvQuantMode"),
    ("cache_mode", "CacheMode"),
    ("rope_mode", "RopeMode"),
)


@cache
def _log_active(cache_width: int, tokens: int) -> None:
    logging.getLogger("vllm").info("CANNBot MLA Prolog active: cache_width=%d tokens=%d.", cache_width, tokens)


def _adapt_weekly_op(operation):
    def weekly_quant_mla_prolog(**kwargs):
        for argument, enum_name in WEEKLY_MODE_ENUMS:
            kwargs[argument] = getattr(operation, enum_name)(kwargs[argument])
        return operation(**kwargs)

    return weekly_quant_mla_prolog


@cache
def _get_dsl_op():
    try:
        module = import_module(LEGACY_DSL_OP_MODULE)
    except ImportError:
        try:
            module = import_module(WEEKLY_DSL_OP_MODULE)
        except ImportError as weekly_error:
            raise ImportError(
                "A5 NoPE MLA Prolog requires either ops.quant_mla_prolog or the CANN "
                "cann_ops_transformer quant_mla_prolog package for Linux aarch64 / Python 3.12."
            ) from weekly_error
        operation = getattr(module, "quant_mla_prolog", None)
        if not callable(operation):
            raise ImportError(f"The installed CANN package must expose {WEEKLY_DSL_OP_MODULE}.quant_mla_prolog")
        return _adapt_weekly_op(operation)
    operation = getattr(module, "quant_mla_prolog", None)
    if not callable(operation):
        raise ImportError("The installed operator wheel must expose ops.quant_mla_prolog.quant_mla_prolog")
    return operation


torch.library.define(
    "vllm_ascend::quant_mla_prolog",
    "(Tensor x, Tensor wqa, Tensor wqb, Tensor wkva, Tensor wkb, Tensor descale_x, "
    "Tensor descale_wqa, Tensor descale_wqb, Tensor descale_wkva, Tensor norm_weight_qa, "
    "Tensor norm_weight_kva, Tensor(a!) kv_cache, Tensor cache_index, *, float norm_eps, "
    "int kv_cache_quant_mode=0, bool return_qr=False) -> (Tensor, Tensor, Tensor, Tensor)",
)


@torch.library.register_fake("vllm_ascend::quant_mla_prolog")
def _quant_mla_prolog_fake(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkva,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    *,
    norm_eps,
    kv_cache_quant_mode=0,
    return_qr=False,
):
    tokens = x.shape[0]
    rank = norm_weight_qa.shape[0]
    return (
        x.new_empty((tokens, wkb.shape[0], KV_LORA_RANK), dtype=torch.bfloat16),
        x.new_empty((0,), dtype=torch.float32),
        x.new_empty((tokens, rank) if return_qr else (0,), dtype=torch.float8_e4m3fn),
        x.new_empty((tokens, rank // MX_GROUP_SIZE) if return_qr else (0,), dtype=torch.uint8),
    )


def _cache_view(kv_cache, mode):
    if mode not in (0, 3):
        raise ValueError("quant_mla_prolog supports BF16 or packed FP8 C8 cache only")
    if kv_cache.ndim not in (3, 4) or not kv_cache.is_contiguous():
        raise ValueError("kv_cache must be contiguous PA_BSND storage; copies are not permitted")
    width = kv_cache.shape[-1]
    if mode == 0 and width != KV_LORA_RANK:
        raise ValueError(f"BF16 kv_cache width must be {KV_LORA_RANK}")
    if mode == 3 and width not in (PACKED_CACHE_BYTES, MQSMLA_CACHE_BYTES):
        raise ValueError(f"C8 kv_cache width must be {PACKED_CACHE_BYTES} or {MQSMLA_CACHE_BYTES}")
    expected = (*kv_cache.shape[:2], width) if kv_cache.ndim == 3 else (*kv_cache.shape[:2], 1, width)
    if tuple(kv_cache.shape) != expected:
        raise ValueError(f"kv_cache shape must be {expected}")
    dtypes = (torch.bfloat16,) if mode == 0 else (torch.uint8, torch.int8, torch.float8_e4m3fn)
    if kv_cache.dtype not in dtypes:
        raise TypeError("kv_cache dtype does not match kv_cache_quant_mode")
    if kv_cache.device.type in ("npu", "privateuseone"):
        import torch_npu

        if torch_npu.get_npu_format(kv_cache) not in (0, 2):
            raise ValueError("kv_cache must use linear ND storage")
    result = kv_cache.view(*kv_cache.shape[:2], 1, width)
    return result if mode == 0 else result.view(torch.float8_e4m3fn)


def _quant_mla_prolog_impl(
    x,
    wqa,
    wqb,
    wkva,
    wkb,
    descale_x,
    descale_wqa,
    descale_wqb,
    descale_wkva,
    norm_weight_qa,
    norm_weight_kva,
    kv_cache,
    cache_index,
    *,
    norm_eps,
    kv_cache_quant_mode=0,
    return_qr=False,
):
    # The original cache crosses the mutable dispatcher boundary. Only then make
    # storage-preserving views, including nonzero storage offsets and C8 bytes.
    cache_view = _cache_view(kv_cache, kv_cache_quant_mode)
    scales = (descale_x, descale_wqa, descale_wqb, descale_wkva)
    if any(value.dtype != torch.uint8 for value in scales):
        raise TypeError("quant_mla_prolog dispatcher MX scales must be uint8 byte views")
    if x.shape[0] == 0:
        return _quant_mla_prolog_fake(
            x,
            wqa,
            wqb,
            wkva,
            wkb,
            *scales,
            norm_weight_qa,
            norm_weight_kva,
            kv_cache,
            cache_index,
            norm_eps=norm_eps,
            kv_cache_quant_mode=kv_cache_quant_mode,
            return_qr=return_qr,
        )
    operation = _get_dsl_op()
    # The 528B path keeps the original cache and slots unchanged. The 544B
    # bridge isolates vendor writes in contiguous temporary rows so negative
    # padding slots cannot touch the persistent cache.
    temporary_cache = None
    vendor_cache = cache_view
    vendor_cache_index = cache_index
    if kv_cache_quant_mode == 3 and kv_cache.shape[-1] == MQSMLA_CACHE_BYTES:
        tokens = x.shape[0]
        temporary_block_size = max(16, (tokens + 15) // 16 * 16)
        temporary_cache = torch.empty(
            (1, temporary_block_size, 1, PACKED_CACHE_BYTES), dtype=torch.uint8, device=kv_cache.device
        )
        vendor_cache = temporary_cache.view(torch.float8_e4m3fn)
        vendor_cache_index = torch.arange(tokens, dtype=cache_index.dtype, device=cache_index.device)
    # Do not call a private/native entry or retry after a potentially mutating
    # failure. A compatible public API detects stream capture itself. Direct
    # cache writers require in-range, unique nonnegative slots during replay.
    q, q_scale, qr, qr_scale = operation(
        x=x,
        wqa=wqa,
        wqb=wqb,
        wkva=wkva,
        wkb=wkb,
        descale_x=descale_x.view(torch.float8_e8m0fnu),
        descale_wqa=descale_wqa.view(torch.float8_e8m0fnu),
        descale_wqb=descale_wqb.view(torch.float8_e8m0fnu),
        descale_wkva=descale_wkva.view(torch.float8_e8m0fnu),
        norm_weight_qa=norm_weight_qa,
        norm_weight_kva=norm_weight_kva,
        kv_cache=vendor_cache,
        cache_index=vendor_cache_index,
        quant_scale_kv=None,
        rope_sin=None,
        rope_cos=None,
        norm_eps=norm_eps,
        w_qr_quant_mode=1,
        qkv_quant_mode=0 if kv_cache_quant_mode == 0 else 1,
        cache_mode=0,
        qr_scale=1.0,
        kvr_scale=1.0,
        rope_mode=0,
        return_qr=return_qr,
    )
    if temporary_cache is not None:
        tokens = x.shape[0]
        cache_bytes = cache_view.view(torch.uint8).view(-1, MQSMLA_CACHE_BYTES)
        temporary_bytes = temporary_cache.view(-1, PACKED_CACHE_BYTES)[:tokens]
        converted_scales = (
            temporary_bytes[:, KV_LORA_RANK:]
            .view(torch.float32)
            .repeat_interleave(MQSMLA_SCALE_REPEATS, dim=-1)
            .to(torch.bfloat16)
            .view(torch.uint8)
        )
        # A static loop serializes slot 0 with padding rows mapped to row 0.
        # Invalid rows read and rewrite the current row 0, never vendor data.
        for token in range(tokens):
            slot = cache_index[token]
            target_index = slot.clamp(min=0).reshape(1)
            target = cache_bytes.index_select(0, target_index)
            valid = slot >= 0
            payload = torch.where(valid, temporary_bytes[token, :KV_LORA_RANK], target[0, :KV_LORA_RANK])
            scales = torch.where(valid, converted_scales[token], target[0, KV_LORA_RANK:])
            cache_bytes[:, :KV_LORA_RANK].index_copy_(0, target_index, payload.unsqueeze(0))
            cache_bytes[:, KV_LORA_RANK:].index_copy_(0, target_index, scales.unsqueeze(0))
    if qr_scale.dtype != torch.float8_e8m0fnu:
        raise TypeError("CANNBot query-norm scales must be E8M0")
    _log_active(kv_cache.shape[-1], x.shape[0])
    return q, q_scale, qr, qr_scale.view(torch.uint8)


@torch.library.impl("vllm_ascend::quant_mla_prolog", "Functionalize")
def _reject_functionalization(*args, **kwargs):
    raise RuntimeError(
        "quant_mla_prolog requires storage-preserving mutable-cache execution; "
        "functionalization with cache clone/copy-back is unsupported. "
        "Keep the cache writer behind the existing opaque MLA attention boundary."
    )


torch.library.impl("vllm_ascend::quant_mla_prolog", "PrivateUse1", _quant_mla_prolog_impl)

quant_mla_prolog = torch.ops.vllm_ascend.quant_mla_prolog.default
