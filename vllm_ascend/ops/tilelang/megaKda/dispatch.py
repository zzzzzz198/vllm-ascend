# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Substitute WholeKDA at the GLM-5.3-Flash KDA operator boundary."""

import torch
from vllm.config import CUDAGraphMode, VllmConfig
from vllm.forward_context import ForwardContext
from vllm.logger import logger
from vllm.model_executor.layers.linear import UnquantizedLinearMethod
from vllm.v1.attention.backends.gdn_attn import GDNAttentionMetadata

from vllm_ascend.attention.utils import (
    maybe_save_kv_layer_to_connector,
    wait_for_kv_layer_from_connector,
)
from vllm_ascend.ops.tilelang import HAS_TILELANG

_PACKED_INPUTS_KEY = "glm53_flash_whole_kda_inputs"
_MAX_BATCH = 10
_MAX_VERIFY_TOKENS = 8


def supports_whole_kda(layer, config: VllmConfig) -> bool:
    return (
        HAS_TILELANG
        and layer.use_recoverssm
        and layer.tp_size == layer.pcp_size == 1
        and layer.projection_tp is None
        and (layer.hidden_size, layer.num_heads, layer.head_dim, layer.conv_size) == (4096, 64, 128, 4)
        and config.lora_config is None
    )


def try_whole_kda(
    layer, hidden_states: torch.Tensor, metadata: GDNAttentionMetadata | None, context: ForwardContext
) -> torch.Tensor | None:
    if (
        not isinstance(metadata, GDNAttentionMetadata)
        or metadata.num_prefills
        or metadata.num_decodes
        or not metadata.num_spec_decodes
        or hidden_states.device.type != "npu"
        or hidden_states.dtype != torch.bfloat16
        or not hidden_states.is_contiguous()
        or layer._merged_conv_weight is None
    ):
        return None

    # The FULL graph builder stages an address-stable, padded metadata tensor.
    # Graph capture can present runtime mode NONE from inside the captured call.
    packed = getattr(metadata, "whole_kda", None) if getattr(metadata, "whole_kda_graph", False) else None
    if packed is not None:
        if context.cudagraph_runtime_mode not in (CUDAGraphMode.NONE, CUDAGraphMode.FULL):
            return None
        batch = packed.size(1)
        tokens = layer.num_spec + 1
    else:
        batch = metadata.num_spec_decodes
        if (
            context.cudagraph_runtime_mode != CUDAGraphMode.NONE
            or batch > _MAX_BATCH
            or metadata.num_actual_tokens != hidden_states.shape[0]
            or torch.npu.is_current_stream_capturing()
        ):
            return None
        tokens, remainder = divmod(metadata.num_actual_tokens, batch)
        if remainder:
            return None
    rows = batch * tokens
    if not 2 <= tokens <= min(layer.num_spec + 1, _MAX_VERIFY_TOKENS) or rows > hidden_states.shape[0]:
        return None
    records = layer.recoverssm_records
    assert records is not None
    decay_cache, normalized_key_cache = records.decay_cache, records.normalized_key_cache
    if decay_cache is None or normalized_key_cache is None:
        return None
    conv, state = layer.kv_cache
    history = conv.size(-1 if layer._conv_state_dim_first else -2)
    max_accepted = history - 2
    if (
        tokens > min(max_accepted, records.correction.size(2), records.key_gate.size(2))
        or batch > min(records.correction.size(0), records.key_gate.size(0))
        or not records.key_gate.is_contiguous()
        or not decay_cache.is_contiguous()
        or not normalized_key_cache.is_contiguous()
    ):
        return None
    weights = (
        (layer.in_proj_qkvbfg_a, (24896, 4096)),
        (layer.f_b_proj, (8192, 128)),
        (layer.g_b_proj, (8192, 128)),
    )
    fuse_output = isinstance(layer.o_proj.quant_method, UnquantizedLinearMethod)
    if fuse_output:
        weights += ((layer.o_proj, (4096, 8192)),)
    if any(
        not isinstance(module.quant_method, UnquantizedLinearMethod)
        or module.weight.shape != shape
        or module.weight.dtype != torch.bfloat16
        for module, shape in weights
    ):
        return None

    from vllm_ascend.ops.tilelang.megaKda.kda import WholeKDA

    binding = layer._whole_kda_binding
    needs_binding = binding is None or binding[0] is not conv or binding[1] is not state or binding[2] is not records
    if needs_binding and not WholeKDA.supports_tuned_device(hidden_states.device):
        layer._enable_whole_kda = False
        return None

    if packed is None:
        cache_bounds = (conv.size(0), state.size(0), max_accepted)
        packed = _get_whole_kda_inputs(context, metadata, tokens, cache_bounds)
        if packed is None:
            return None

    if needs_binding:
        try:
            verify = WholeKDA(layer, records_by_request=True, fuse_output=fuse_output)
        except ValueError as exc:
            logger.warning_once("GLM KDA TileLang cache binding rejected: %s", exc)
            layer._enable_whole_kda = False
            return None
        binding = layer._whole_kda_binding = (conv, state, records, verify)

    wait_for_kv_layer_from_connector(layer.prefix)
    verify_input = hidden_states if rows == hidden_states.shape[0] else hidden_states[:rows]
    output = binding[3](verify_input, packed)
    if not fuse_output:
        output = layer.o_proj(output)[0]
    maybe_save_kv_layer_to_connector(layer.prefix, [])
    logger.info_once("WholeKDA active on GLM-5.3-Flash (TileLang output projection: %s).", fuse_output)
    if getattr(metadata, "whole_kda_graph", False):
        logger.info_once("WholeKDA captured in GLM-5.3-Flash FULL decode graph (%d request slots).", batch)
    return output


def _get_whole_kda_inputs(
    context: ForwardContext, metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    # ForwardContext is recreated for each step, even when metadata buffers are reused.
    cache = context.additional_kwargs.setdefault(_PACKED_INPUTS_KEY, {})
    key = (id(metadata), tokens, cache_bounds)
    if key not in cache:
        cache[key] = _prepare_whole_kda_inputs(metadata, tokens, cache_bounds)
    return cache[key]


def _prepare_whole_kda_inputs(
    metadata: GDNAttentionMetadata, tokens: int, cache_bounds: tuple[int, int, int]
) -> torch.Tensor | None:
    batch = metadata.num_spec_decodes
    indices = metadata.spec_state_indices_tensor
    spec = getattr(metadata, "spec_decode_metadata", None)
    if indices is None or spec is None:
        return None
    conv = spec.spec_causal_conv1d
    pages = conv.cache_indices
    if pages.ndim == 2:
        pages = pages[:, 0]
    positions = metadata.spec_query_start_loc
    if (
        positions is None
        or positions.numel() != batch + 1
        or indices.size(0) != batch
        or pages.numel() != batch
        or conv.num_accepted_tokens.numel() != batch
    ):
        return None
    checkpoint = indices[:, 0]
    accepted = conv.num_accepted_tokens
    max_conv, max_state, max_accepted = cache_bounds
    # Only real, uniform requests with allocated pages can enter this kernel.
    # Check once per cache group, whose metadata is shared across its layers.
    valid = (
        ((pages > 0) & (pages < max_conv)).all()
        & ((checkpoint > 0) & (checkpoint < max_state)).all()
        & ((accepted >= 1) & (accepted <= max_accepted)).all()
        & (positions[0] == 0)
        & ((positions[1:] - positions[:-1]) == tokens).all()
    )
    if not valid.item():
        return None
    return torch.stack((pages, checkpoint, accepted)).to(torch.int32)
