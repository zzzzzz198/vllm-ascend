# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Focused CANNBot MTP smoke tests; this is not a full-model acceptance test."""

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.device.device_config import check_ascend_device_type, is_950
from vllm_ascend.ops import packaged_mla_prolog as prolog
from vllm_ascend.ops.triton import glm5_next_lightning_indexer as indexer

MTP_TOKENS = 4
HIDDEN_SIZE = 1024
Q_LORA_RANK = 640
NUM_HEADS = 2
KV_LORA_RANK = 512
CACHE_BLOCKS = 4
CACHE_BLOCK_SIZE = 16
INDEX_HEAD_DIM = 128
INDEX_HEADS = 32
POOL_SIZE = 4
INDEX_TOPK = 2048
OUTPUT_WIDTH = INDEX_TOPK + POOL_SIZE - 1


@pytest.fixture(scope="module", autouse=True)
def require_a5():
    if not torch.npu.is_available():
        pytest.skip("CANNBot MTP tests require an NPU")
    check_ascend_device_type()
    if not is_950():
        pytest.skip("CANNBot MTP tests require Ascend 950")
    torch.npu.set_device(0)


def _fp8(shape, generator, scale=0.01):
    return (torch.randn(shape, generator=generator, dtype=torch.float32) * scale).to(torch.float8_e4m3fn).npu()


def _prolog_inputs(cache_mode, cache_width=528):
    generator = torch.Generator().manual_seed(20261201)
    inputs = dict(
        x=_fp8((MTP_TOKENS, HIDDEN_SIZE), generator, 0.1),
        wqa=_fp8((Q_LORA_RANK, HIDDEN_SIZE), generator),
        wqb=_fp8((NUM_HEADS * 256, Q_LORA_RANK), generator),
        wkva=_fp8((KV_LORA_RANK, HIDDEN_SIZE), generator),
        wkb=(torch.randn(NUM_HEADS, 256, KV_LORA_RANK, generator=generator) * 0.01).bfloat16().npu(),
        norm_weight_qa=torch.ones(Q_LORA_RANK, dtype=torch.float32, device="npu"),
        norm_weight_kva=torch.ones(KV_LORA_RANK, dtype=torch.float32, device="npu"),
        cache_index=torch.tensor([2, 3, 8, 9], dtype=torch.int64, device="npu"),
        norm_eps=1e-5,
        return_qr=True,
    )
    for name, shape in (
        ("descale_x", (MTP_TOKENS, HIDDEN_SIZE // 32)),
        ("descale_wqa", (Q_LORA_RANK, HIDDEN_SIZE // 64, 2)),
        ("descale_wqb", (NUM_HEADS * 256, Q_LORA_RANK // 64, 2)),
        ("descale_wkva", (KV_LORA_RANK, HIDDEN_SIZE // 64, 2)),
    ):
        inputs[name] = torch.full(shape, 127, dtype=torch.uint8, device="npu")
    width = KV_LORA_RANK if cache_mode == 0 else cache_width
    dtype = torch.bfloat16 if cache_mode == 0 else torch.uint8
    cache = torch.zeros(CACHE_BLOCKS, CACHE_BLOCK_SIZE, width, dtype=dtype, device="npu")
    return inputs, cache


def _run_prolog(inputs, cache, cache_mode):
    return prolog.quant_mla_prolog(**inputs, kv_cache=cache, kv_cache_quant_mode=cache_mode)


def _assert_prolog_outputs(outputs):
    q, descale_q, qr, descale_qr = outputs
    assert q.shape == (MTP_TOKENS, NUM_HEADS, KV_LORA_RANK) and q.dtype == torch.bfloat16
    assert descale_q.shape == (0,) and descale_q.dtype == torch.float32
    assert qr.shape == (MTP_TOKENS, Q_LORA_RANK) and qr.dtype == torch.float8_e4m3fn
    assert descale_qr.shape == (MTP_TOKENS, Q_LORA_RANK // 32) and descale_qr.dtype == torch.uint8
    assert torch.isfinite(q.float()).all().item()


@pytest.mark.parametrize("cache_mode", [0, 3])
@torch.inference_mode()
def test_cannbot_mtp_multitoken_graph_replay(cache_mode):
    inputs, cache = _prolog_inputs(cache_mode)
    cache_pointer = cache.data_ptr()
    _run_prolog(inputs, cache, cache_mode)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_outputs = _run_prolog(inputs, cache, cache_mode)

    generator = torch.Generator().manual_seed(31)
    for slots in ([2, 3, 8, 9], [4, 5, 12, 13], [6, 7, -1, -1]):
        inputs["x"].copy_(_fp8(inputs["x"].shape, generator, 0.1))
        inputs["cache_index"].copy_(torch.tensor(slots, dtype=torch.int64, device="npu"))
        cache.zero_()
        reference_cache = torch.zeros_like(cache)
        reference_outputs = _run_prolog(inputs, reference_cache, cache_mode)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()

        _assert_prolog_outputs(graph_outputs)
        for actual, expected in zip(graph_outputs, reference_outputs):
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(cache.cpu(), reference_cache.cpu(), rtol=0, atol=0)
        assert cache.data_ptr() == cache_pointer


def _copy_528_row_to_544(source, target):
    target[:KV_LORA_RANK].copy_(source[:KV_LORA_RANK])
    scales = source[KV_LORA_RANK:].view(torch.float32).repeat_interleave(4).to(torch.bfloat16)
    target[KV_LORA_RANK:].view(torch.bfloat16).copy_(scales)


@torch.inference_mode()
def test_cannbot_mqsmla_544_multitoken_eager():
    inputs, cache = _prolog_inputs(3, cache_width=544)
    slots = [0, -1, 8, -1]
    inputs["cache_index"].copy_(torch.tensor(slots, dtype=torch.int64, device="npu"))
    initial = ((torch.arange(cache.numel(), device="npu") + 17) % 256).to(torch.uint8).reshape(cache.shape)
    cache.copy_(initial)
    cache_pointer = cache.data_ptr()

    vendor_cache = torch.zeros((1, 16, 1, 528), dtype=torch.uint8, device="npu")
    reference_inputs = dict(inputs)
    reference_inputs["cache_index"] = torch.arange(MTP_TOKENS, dtype=torch.int64, device="npu")
    reference_outputs = _run_prolog(reference_inputs, vendor_cache, 3)
    outputs = _run_prolog(inputs, cache, 3)
    torch.npu.synchronize()

    expected_cache = initial.clone()
    expected_rows = expected_cache.view(-1, 544)
    for token, slot in enumerate(slots):
        if slot >= 0:
            _copy_528_row_to_544(vendor_cache[0, token, 0], expected_rows[slot])
    _assert_prolog_outputs(outputs)
    for actual, expected in zip(outputs, reference_outputs):
        torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(cache.cpu(), expected_cache.cpu(), rtol=0, atol=0)
    assert cache.data_ptr() == cache_pointer


@torch.inference_mode()
def test_cannbot_mqsmla_544_graph_replay_negative_slots():
    inputs, cache = _prolog_inputs(3, cache_width=544)
    cache_pointer = cache.data_ptr()
    _run_prolog(inputs, cache, 3)
    torch.npu.synchronize()

    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        graph_outputs = _run_prolog(inputs, cache, 3)

    generator = torch.Generator().manual_seed(47)
    initial = ((torch.arange(cache.numel(), device="npu") + 29) % 256).to(torch.uint8).reshape(cache.shape)
    for slots in ([0, -1, 8, 9], [-1, 0, 12, -1], [6, 7, -1, -1]):
        inputs["x"].copy_(_fp8(inputs["x"].shape, generator, 0.1))
        inputs["cache_index"].copy_(torch.tensor(slots, dtype=torch.int64, device="npu"))
        cache.copy_(initial)
        reference_cache = initial.clone()
        reference_outputs = _run_prolog(inputs, reference_cache, 3)
        torch.npu.synchronize()
        graph.replay()
        torch.npu.synchronize()

        _assert_prolog_outputs(graph_outputs)
        for actual, expected in zip(graph_outputs, reference_outputs):
            torch.testing.assert_close(actual.cpu(), expected.cpu(), rtol=0, atol=0)
        torch.testing.assert_close(cache.cpu(), reference_cache.cpu(), rtol=0, atol=0)
        assert cache.data_ptr() == cache_pointer


def _assert_selection(result, query, cache, weights, ends, pool_lens, table, positions):
    result, query, cache, weights = (value.cpu() for value in (result, query, cache, weights))
    start = 0
    for request, end in enumerate(ends.tolist()):
        for row in range(start, end):
            position = int(positions[row])
            count = min((position + 1) // POOL_SIZE, int(pool_lens[request]))
            ids = torch.arange(count)
            keys = cache[table[request, ids // CACHE_BLOCK_SIZE].long(), ids % CACHE_BLOCK_SIZE, 0].float()
            per_head_scores = query[row].float() @ keys.T
            scores = (per_head_scores * weights[row].float()[:, None]).sum(0)
            selected = torch.topk(scores, min(INDEX_TOPK // POOL_SIZE, count)).indices
            history = (selected[:, None] * POOL_SIZE + torch.arange(POOL_SIZE)).flatten()
            expected = torch.full((OUTPUT_WIDTH,), -1, dtype=torch.int32)
            expected[: history.numel()] = history.to(torch.int32)
            tail_start = (position + 1) // POOL_SIZE * POOL_SIZE
            tail = torch.arange(tail_start, position + 1, dtype=torch.int32)
            tail_column = min(tail_start, INDEX_TOPK)
            expected[tail_column : tail_column + tail.numel()] = tail
            actual = result[row, 0]
            torch.testing.assert_close(
                actual[:INDEX_TOPK].sort().values,
                expected[:INDEX_TOPK].sort().values,
                rtol=0,
                atol=0,
            )
            torch.testing.assert_close(actual[INDEX_TOPK:], expected[INDEX_TOPK:], rtol=0, atol=0)
            torch.testing.assert_close(actual[tail_column : tail_column + tail.numel()], tail, rtol=0, atol=0)
        start = end


@torch.inference_mode()
def test_mtp_topk_multitoken_graph_replay():
    generator = torch.Generator().manual_seed(19)
    ends = torch.tensor([2, MTP_TOKENS], dtype=torch.int32)
    table = torch.randperm(3, generator=generator).reshape(3, 1).to(torch.int32)
    cache = torch.randn(3, CACHE_BLOCK_SIZE, 1, INDEX_HEAD_DIM, generator=generator).bfloat16().npu()
    cache_before = cache.clone()
    query = torch.randn(MTP_TOKENS, INDEX_HEADS, INDEX_HEAD_DIM, generator=generator).bfloat16().npu()
    weights = torch.randn(MTP_TOKENS, INDEX_HEADS, generator=generator).bfloat16().npu()
    pool_lens = torch.tensor([4, 4], dtype=torch.int32)
    positions = torch.tensor([0, 1, 14, 15])
    device_lens, device_positions = pool_lens.npu(), positions.npu()
    output_buffer = torch.full((MTP_TOKENS, OUTPUT_WIDTH), -1, dtype=torch.int32, device="npu")
    args = (query, cache, weights, ends.npu(), device_lens, table.npu(), device_positions)
    kwargs = dict(
        index_topk=INDEX_TOPK,
        index_kpool=POOL_SIZE,
        max_pool_seq_len=4,
        output_buffer=output_buffer,
        pack_tail=True,
    )

    indexer.glm5_next_lightning_indexer_triton(*args, **kwargs)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = indexer.glm5_next_lightning_indexer_triton(*args, **kwargs)

    for step in range(2):
        if step:
            query.copy_(torch.randn(query.shape, generator=generator).bfloat16().npu())
            weights.copy_(torch.randn(weights.shape, generator=generator).bfloat16().npu())
            pool_lens[0] = 2
            positions = torch.tensor([5, 6, 10, 11])
            device_lens.copy_(pool_lens)
            device_positions.copy_(positions)
        graph.replay()
        torch.npu.synchronize()
        assert result.shape == (MTP_TOKENS, 1, OUTPUT_WIDTH) and result.dtype == torch.int32
        assert result.data_ptr() == output_buffer.data_ptr()
        _assert_selection(result, query, cache, weights, ends, pool_lens, table, positions)
        torch.testing.assert_close(cache, cache_before, rtol=0, atol=0)
