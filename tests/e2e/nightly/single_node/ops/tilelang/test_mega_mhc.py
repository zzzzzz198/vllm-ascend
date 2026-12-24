# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

"""Single-card numerical and replay coverage on a 32-Cube Ascend 950."""

import pytest
import torch
import torch_npu
from vllm.model_executor.kernels.mhc.torch import mhc_post_torch, mhc_pre_torch

from vllm_ascend.ops.tilelang import HAS_TILELANG
from vllm_ascend.ops.tilelang.mega_mhc import kernel, mega_mhc, prepare_weights
from vllm_ascend.ops.tilelang.mega_mhc.schedule import select


@pytest.mark.skipif(not HAS_TILELANG, reason="TileLang is required")
@pytest.mark.parametrize(
    "tokens",
    [
        1,
        6,
        16,
        17,
        24,
        25,
        32,
        33,
        49,
        60,
        61,
        128,
        176,
        177,
        183,
        192,
        193,
        276,
        292,
        516,
        912,
        1024,
        1028,
        1488,
        1536,
        1792,
        2048,
        2056,
        3072,
        4080,
        4096,
    ],
)
def test_mega_mhc(tokens):
    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device).cube_core_num != 32:
        pytest.skip("Requires a 32-Cube device")
    torch.manual_seed(1024 + tokens)

    def rand(*shape):
        return torch.randn(*shape, device=device, dtype=torch.float32)

    x = rand(tokens, 4096).bfloat16()
    r = rand(tokens, 4, 4096).bfloat16()
    p = rand(tokens, 4, 1).sigmoid() * 2
    c = rand(tokens, 4, 4).softmax(-1)
    fn = rand(24, 16384) / 16384
    scale = torch.rand(3, device=device, dtype=torch.float32)
    base = rand(24) * 0.1
    norm = (1 + rand(4096) * 0.1).bfloat16()
    args = (x, r, p, c, fn, scale, base, norm, *prepare_weights(fn, norm), 1e-5, 1e-5, 1e-6)

    def check(actual):
        mixed = mhc_post_torch(x, r, p, c)
        post, comb, y = mhc_pre_torch(mixed, fn, scale, base, 1e-5, 1e-6, 1e-6, 2.0, 20)
        y = torch_npu.npu_rms_norm(y, norm, epsilon=1e-5)[0]
        for result, ref in zip(actual, (mixed, post, comb, y)):
            assert result.shape == ref.shape
            threshold = 4e-3 if result.dtype == torch.bfloat16 else 1e-4
            a, b = result.float(), ref.float()
            assert torch.isfinite(a).all()
            close = (a - b).abs() <= threshold * torch.maximum(a.abs(), b.abs()).clamp_min(1)
            assert close.float().mean() >= 0.999

    stream = torch.npu.Stream()
    stream.wait_stream(torch.npu.current_stream())
    with torch.npu.stream(stream):
        plan = select(tokens, is_pr=kernel(device).is_pr)
        kernel(device).compile((plan.kernel, plan.args))
        check(mega_mhc(*args))
        assert (plan.kernel, plan.args) in kernel(device)._compiled_cache
        graph = torch.npu.NPUGraph()
        with torch.npu.graph(graph, stream=stream):
            actual = mega_mhc(*args)
        x.neg_()
        graph.replay()
        check(actual)
    torch.npu.current_stream().wait_stream(stream)
