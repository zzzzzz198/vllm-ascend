# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Read and write KDA state rows in the fused kernel's K-first layout."""

import torch
from vllm.triton_utils import tl, triton

_TILE = 32


@triton.jit
def _copy_transposed_kda_state(
    cache_ptr,
    packed_ptr,
    indices_ptr,
    history_ptr,
    cache_row_stride: tl.int64,
    index_stride,
    history_stride,
    HEADS: tl.constexpr,
    VALUES: tl.constexpr,
    KEYS: tl.constexpr,
    TILE: tl.constexpr,
    TO_CACHE: tl.constexpr,
):
    column_tiles: tl.constexpr = triton.cdiv(KEYS, TILE)
    value = tl.program_id(0) // column_tiles * TILE + tl.arange(0, TILE)
    key = tl.program_id(0) % column_tiles * TILE + tl.arange(0, TILE)
    row = tl.program_id(1)
    head = tl.program_id(2)
    if TO_CACHE:
        has_state = True
    else:
        has_state = tl.load(history_ptr + row * history_stride).to(tl.int1)
    slot = tl.load(indices_ptr + row * index_stride, mask=has_state, other=0).to(tl.int64)
    cache_base = cache_ptr + slot * cache_row_stride + head * VALUES * KEYS
    packed_base = packed_ptr + (row.to(tl.int64) * HEADS + head) * KEYS * VALUES
    vk = cache_base + value[:, None] * KEYS + key[None, :]
    kv = packed_base + key[:, None] * VALUES + value[None, :]
    vk_mask = (value[:, None] < VALUES) & (key[None, :] < KEYS)
    kv_mask = (key[:, None] < KEYS) & (value[None, :] < VALUES)
    if TO_CACHE:
        state = tl.load(kv, mask=kv_mask, other=0)
        tl.store(vk, tl.trans(state), mask=vk_mask)
    else:
        state = tl.load(vk, mask=vk_mask & has_state, other=0)
        tl.store(kv, tl.trans(state), mask=kv_mask)


def _copy_state(
    cache: torch.Tensor,
    packed: torch.Tensor,
    indices: torch.Tensor,
    has_initial_state: torch.Tensor | None,
) -> None:
    if not packed.numel():
        return
    assert cache[0].is_contiguous() and packed.is_contiguous()
    assert indices.ndim == 1 and indices.device == cache.device == packed.device
    assert indices.dtype in (torch.int32, torch.int64)
    heads, values, keys = cache.shape[1:]
    assert packed.shape == (indices.numel(), heads, keys, values)
    to_cache = has_initial_state is None
    if has_initial_state is not None:
        assert has_initial_state.shape == indices.shape and has_initial_state.device == indices.device
    _copy_transposed_kda_state[(triton.cdiv(values, _TILE) * triton.cdiv(keys, _TILE), indices.numel(), heads)](
        cache,
        packed,
        indices,
        has_initial_state,
        cache.stride(0),
        indices.stride(0),
        0 if to_cache else has_initial_state.stride(0),
        heads,
        values,
        keys,
        _TILE,
        to_cache,
    )


def gather_kda_state_k_first(
    cache: torch.Tensor, indices: torch.Tensor, has_initial_state: torch.Tensor
) -> torch.Tensor:
    """Gather V-first cache rows into dense FP32 K-first state, zeroing fresh rows."""
    if cache.device.type != "npu":
        slots = torch.where(has_initial_state, indices, 0).long()
        rows = cache.index_select(0, slots).transpose(-1, -2).float()
        return torch.where(has_initial_state[:, None, None, None], rows, 0).contiguous()
    heads, values, keys = cache.shape[1:]
    packed = cache.new_empty((indices.numel(), heads, keys, values), dtype=torch.float32)
    _copy_state(cache, packed, indices, has_initial_state)
    return packed


def scatter_kda_state_k_first_(cache: torch.Tensor, indices: torch.Tensor, packed: torch.Tensor) -> None:
    """Store dense K-first state in unique V-first cache slots."""
    if cache.device.type != "npu":
        cache.index_copy_(0, indices.long(), packed.transpose(-1, -2).to(cache.dtype))
        return
    _copy_state(cache, packed, indices, None)
