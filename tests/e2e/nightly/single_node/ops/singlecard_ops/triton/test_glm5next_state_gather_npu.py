# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import pytest
import torch
import torch_npu  # noqa: F401

from vllm_ascend.models.glm5next.ops.state_ops import gather_initial_states
from vllm_ascend.ops.kda import run_chunk_kda
from vllm_ascend.ops.kda_chunk32 import KDA_FUSED_CHUNK_SIZE, _prepared_launcher, try_prepared_chunk32
from vllm_ascend.ops.triton.kda.state_io import gather_kda_state_k_first, scatter_kda_state_k_first_


@pytest.mark.parametrize("poison", [float("nan"), float("inf"), -float("inf")])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
def test_gather_fresh_and_existing_states_with_poison_npu(poison, dtype):
    state = torch.full((4, 1, 4, 4), 7.0, device="npu", dtype=dtype)
    state[0] = poison
    state[1] = poison
    saved = state.clone()
    indices = torch.tensor([-1, 3, 100, 1, 0], device="npu", dtype=torch.int32)
    mask = torch.tensor([False, True, False, True, False], device="npu")
    actual = gather_initial_states(state, indices, mask)
    expected = torch.zeros((5, 1, 4, 4), dtype=dtype)
    expected[1] = 7.0
    expected[3] = poison
    assert actual.dtype == dtype and actual.device == state.device
    torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0, equal_nan=True)
    torch.testing.assert_close(state.cpu(), saved.cpu(), rtol=0, atol=0, equal_nan=True)


def test_gather_graph_replay_observes_changed_history_mask_and_poison():
    state = torch.full((4, 1, 4, 4), float("nan"), device="npu")
    state[2] = 5.0
    indices = torch.tensor([-1, 2], device="npu", dtype=torch.int32)
    mask = torch.tensor([False, True], device="npu")
    gather_initial_states(state, indices, mask)
    torch.npu.synchronize()
    graph = torch.npu.NPUGraph()
    with torch.npu.graph(graph):
        result = gather_initial_states(state, indices, mask)
    graph.replay()
    expected = torch.zeros((2, 1, 4, 4))
    expected[1] = 5.0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)
    # Reuse graph/storage while the active history and poisoned pool row change.
    state[0] = float("inf")
    state[3] = 9.0
    indices.copy_(torch.tensor([3, 100], device="npu", dtype=torch.int32))
    mask.copy_(torch.tensor([True, False], device="npu"))
    graph.replay()
    expected[0] = 9.0
    expected[1] = 0.0
    torch.testing.assert_close(result.cpu(), expected, rtol=0, atol=0)


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16])
@pytest.mark.parametrize("index_dtype", [torch.int32, torch.int64])
@torch.inference_mode()
def test_k_first_state_io_keeps_padded_v_first_cache(dtype, index_dtype):
    shape = (9, 8, 128, 128)
    original = torch.randn(shape).to(dtype)
    backing = original.to("npu")
    cache = backing[1::2]
    selected = torch.tensor([3, 0, 2], device="npu", dtype=index_dtype)
    gather_slots = selected.clone()
    gather_slots[1] = -1
    flags = torch.tensor([True, False, True], device="npu")

    packed = gather_kda_state_k_first(cache, gather_slots, flags)
    expected = original[1::2][[3, 0, 2]].transpose(-1, -2).float().contiguous()
    expected[1].zero_()
    assert packed.dtype == torch.float32 and packed.is_contiguous()
    torch.testing.assert_close(packed.cpu(), expected, rtol=0, atol=0)

    packed.add_(0.25)
    expected_backing = original.clone()
    expected_backing[1::2][[3, 0, 2]] = (expected + 0.25).transpose(-1, -2).to(dtype)
    scatter_kda_state_k_first_(cache, selected, packed)
    torch.testing.assert_close(backing.cpu(), expected_backing, rtol=0, atol=0)


@torch.inference_mode()
def test_prepared_chunk32_matches_public_fla_v_first():
    if "Ascend950" not in torch.npu.get_device_name() or _prepared_launcher() is None:
        pytest.skip("Requires Ascend 950 and the verified FLA NPU wheel")

    torch.manual_seed(10)
    q, k, v, gate = [torch.randn((1, 65, 8, 128), device="npu", dtype=torch.bfloat16) * 0.125 for _ in range(4)]
    beta = torch.randn(q.shape[:-1], device="npu", dtype=torch.bfloat16)
    a_log = torch.full((8,), -2.0, device="npu", dtype=torch.float32)
    dt_bias = torch.zeros(8 * 128, device="npu", dtype=torch.float32)
    state_vk = torch.randn((2, 8, 128, 128), device="npu", dtype=torch.float32) * 0.125
    state_kv = state_vk.transpose(-1, -2).contiguous()
    cu = (0, 31, 65)
    indices = (0, 0, 1, 0, 1, 1)
    metadata = tuple(torch.tensor(values, dtype=torch.int64) for values in (cu, indices))

    expected, expected_state = run_chunk_kda(
        q,
        k,
        v,
        gate,
        beta,
        state_vk,
        cu,
        None,
        a_log,
        dt_bias,
        lower_bound=-5.0,
        use_qk_l2norm_in_kernel=True,
        chunk_size=KDA_FUSED_CHUNK_SIZE,
        beta_is_preprocessed=False,
    )
    actual = try_prepared_chunk32(q, k, v, gate, beta, state_kv, metadata, a_log, dt_bias, -5.0)
    assert actual is not None
    output, final_state = actual
    torch.testing.assert_close(output.cpu(), expected.cpu(), rtol=0, atol=0)
    torch.testing.assert_close(final_state.transpose(-1, -2).cpu(), expected_state.cpu(), rtol=0, atol=0)
