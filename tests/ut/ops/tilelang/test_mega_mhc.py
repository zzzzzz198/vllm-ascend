# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from unittest.mock import Mock, patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.ops.tilelang import mega_mhc as mhc
from vllm_ascend.ops.tilelang.mega_mhc.schedule import select


class TestMegaMHC(unittest.TestCase):
    def test_boundaries(self):
        for size, name, args in (
            (1, "split", (12, 16, 1)),
            (24, "split", (12, 16, 1)),
            (25, "row", (12, 4, 1)),
            (96, "row", (12, 4, 2)),
            (97, "packed", (11, 2, 2)),
            (176, "packed", (11, 2, 3)),
            (177, "row", (9, 1, 3)),
            (288, "row", (9, 1, 5)),
            (292, "single", (292, 12)),
            (2048, "pulse", (2, 28)),
        ):
            with self.subTest(tokens=size):
                plan = select(size)
                self.assertEqual((plan.kernel, plan.args), (name, args))
        for size in (0, 289, 16385):
            self.assertIsNone(select(size))

    def test_warmup_deduplicates_dynamic_keys(self):
        keys = mhc.MegaMHC().get_warmup_keys([1, 2, 24, 25, 289, 1808, 1984])
        self.assertEqual(set(keys), {("split", (12, 16, 1)), ("row", (12, 4, 1)), ("dynamic", (2, 28))})

    def test_capture_miss_never_compiles(self):
        kernel = mhc.MegaMHC()
        with (
            patch.object(kernel, "_check_device"),
            patch.object(torch, "npu", create=True) as npu,
            patch.object(kernel, "compile") as compile_fn,
        ):
            npu.is_current_stream_capturing.return_value = True
            self.assertIsNone(kernel.executor(select(64)))
            compile_fn.assert_not_called()

    def test_pack_and_reload(self):
        layer = torch.nn.Module()
        for side in ("attn", "ffn"):
            setattr(layer, f"hc_{side}_fn", torch.randn(24, 16384))
        layer.input_layernorm = torch.nn.LayerNorm(4096)
        layer.post_attention_layernorm = torch.nn.LayerNorm(4096)
        mhc.refresh_weights(layer)
        packed = layer._mhc_attn_packed
        addr = packed.data_ptr()
        layer.hc_attn_fn.zero_()
        layer.hc_attn_fn[1, 4096 + 257] = 7
        mhc.refresh_weights(layer)
        self.assertEqual(addr, layer._mhc_attn_packed.data_ptr())
        self.assertEqual(packed[1, 1, 257].item(), 7)
        self.assertEqual(torch.count_nonzero(packed).item(), 1)
        self.assertFalse(any(k.startswith("_mhc_") for k in layer.state_dict()))

    def test_fake_and_launch_shapes(self):
        with FakeTensorMode():
            for t in (6, 128, 292, 1536, 2056, 3072, 16384):
                x = torch.empty(t, 4096, dtype=torch.bfloat16)
                r = x.new_empty(t, 4, 4096)
                post = torch.empty(t, 4, 1)
                comb = torch.empty(t, 4, 4)
                fn = torch.empty(24, 16384)
                scale, base, norm = torch.empty(3), torch.empty(24), torch.empty(4096)
                weights = mhc.prepare_weights(fn, norm)
                eps = 1e-5, 1e-5, 1e-6
                expected = mhc.mega_mhc(x, r, post, comb, fn, scale, base, norm, *weights, *eps)
                plan = select(t)
                stages = (Mock(), Mock()) if t <= 288 else (Mock(),)
                actual = mhc.launch(plan, stages, x, r, post, comb, *weights[:2], scale, base, weights[2], *eps)
                for out, ref in zip(actual, expected):
                    self.assertEqual((out.shape, out.dtype), (ref.shape, ref.dtype))
                    self.assertTrue(out.is_contiguous())
                self.assertEqual(stages[0].call_args.args[5].numel(), (t + plan.extra + plan.tail) * 4 * 4096)
                self.assertEqual(stages[-1].call_args.args[-5:], (1e-5, 1e-5, 1e-6, 2.0, 1e-6))
