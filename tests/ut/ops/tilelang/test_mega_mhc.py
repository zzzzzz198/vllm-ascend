# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import unittest
from unittest.mock import Mock, patch

import torch
from torch._subclasses.fake_tensor import FakeTensorMode

from vllm_ascend.ops.tilelang import mega_mhc as mhc
from vllm_ascend.ops.tilelang.mega_mhc.schedule import select


class TestMegaMHC(unittest.TestCase):
    def test_device_dispatch(self):
        device = torch.device("cpu", 0)
        self.addCleanup(mhc.kernel.cache_clear)
        with patch.object(torch, "npu", create=True) as npu:
            for name, expected in (("Ascend950PR", True), ("Ascend950DT", False), ("unknown", False)):
                mhc.kernel.cache_clear()
                npu.get_device_name.return_value = name
                owner = mhc.kernel(device)
                self.assertEqual(owner.is_pr, expected)
                self.assertEqual(owner.get_warmup_keys([1])[0][0], "parallel" if expected else "split")
                self.assertIs(mhc.kernel(device), owner)

    def test_dt_dispatch(self):
        for t in range(1, 289):
            if t <= 24:
                self.assertEqual(select(t).kernel, "split")
            elif t <= 60:
                self.assertEqual(select(t).args, (12, 4, 1))
            elif 177 <= t <= 192:
                self.assertEqual(select(t).args, (9, 1, 3))
            else:
                self.assertEqual(select(t), select(t, is_pr=True))

    def test_pr_boundaries(self):
        for size, name, args in (
            (1, "parallel", (4, 4, 1)),
            (24, "parallel", (4, 4, 1)),
            (25, "parallel", (8, 4, 1)),
            (60, "parallel", (8, 4, 1)),
            (61, "row", (12, 4, 1)),
            (96, "row", (12, 4, 2)),
            (97, "packed", (11, 2, 2)),
            (176, "packed", (11, 2, 3)),
            (177, "packed", (12, 2, 3)),
            (192, "packed", (12, 2, 3)),
            (193, "row", (9, 1, 4)),
            (288, "row", (9, 1, 5)),
            (292, "single", (292, 12)),
            (2048, "pulse", (2, 28)),
        ):
            with self.subTest(tokens=size):
                plan = select(size, is_pr=True)
                self.assertEqual((plan.kernel, plan.args), (name, args))
        for size in (0, 289, 16385):
            self.assertIsNone(select(size, is_pr=True))

    def test_warmup_deduplicates_dynamic_keys(self):
        keys = mhc.MegaMHC(is_pr=True).get_warmup_keys([1, 2, 24, 25, 60, 289, 1808, 1984])
        self.assertEqual(set(keys), {("parallel", (4, 4, 1)), ("parallel", (8, 4, 1)), ("dynamic", (2, 28))})

    @patch.object(mhc, "_fused_cann", return_value=None)
    def test_warmup_sizes(self, fused):
        config = Mock()
        config.compilation_config.cudagraph_capture_sizes = [1, 2, 4, 8]
        config.compilation_config.compile_sizes = [512, 1024, "cudagraph_capture_sizes"]
        config.parallel_config.tensor_parallel_size = 8
        config.scheduler_config.max_num_batched_tokens = 1024
        self.assertEqual(mhc.warmup_sizes(config), [1, 2, 4, 8, 64, 128, 512, 1024])
        config.compilation_config.cudagraph_capture_sizes = None
        config.compilation_config.compile_sizes = None
        self.assertEqual(mhc.warmup_sizes(config), [128, 1024])
        fused.return_value = Mock()
        config.compilation_config.cudagraph_capture_sizes = [1, 8]
        self.assertEqual(mhc.warmup_sizes(config), [1, 8])
        config.compilation_config.compile_sizes = [1024]
        self.assertEqual(mhc.warmup_sizes(config), [1, 8, 128, 1024])

    def test_fused_fallback_uses_original_projection(self):
        x, r, p, c, fn, scale, base, norm, weight, packed, gamma = [torch.empty(1) for _ in range(11)]
        x, r = x.bfloat16(), r.bfloat16()
        eps = 1e-5, 1e-5, 1e-6
        with (
            patch.object(mhc, "eligible") as eligible,
            patch.object(mhc, "kernel") as kernel,
            patch.object(mhc, "_fused_cann") as fused,
        ):
            kernel.return_value.executor.return_value = None
            result = mhc._mega_mhc(x, r, p, c, fn, scale, base, norm, weight, packed, gamma, *eps)
            fused.return_value.assert_called_once_with(x, r, p, c, fn, scale, base, gamma, 4, 20, *eps, 2.0)
            self.assertIs(result, fused.return_value.return_value)
            eligible.assert_not_called()

    def test_runtime_only_uses_warmed_keys(self):
        kernel = mhc.MegaMHC()
        with (
            patch.object(kernel, "_check_device"),
            patch.object(torch, "npu", create=True) as npu,
            patch.object(kernel, "compile") as compile_fn,
        ):
            plan = select(1)
            programs = (Mock(), Mock())
            kernel._compiled_cache[plan.kernel, plan.args] = programs
            for capture in (False, True):
                npu.is_current_stream_capturing.return_value = capture
                self.assertIsNone(kernel.executor(select(64)))
                self.assertIs(kernel.executor(select(8)), programs)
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
            for t in (6, 60, 61, 128, 183, 193, 292, 1536, 2056, 3072, 16384):
                x = torch.empty(t, 4096, dtype=torch.bfloat16)
                r = x.new_empty(t, 4, 4096)
                post = torch.empty(t, 4, 1)
                comb = torch.empty(t, 4, 4)
                fn = torch.empty(24, 16384)
                scale, base, norm = torch.empty(3), torch.empty(24), torch.empty(4096)
                weights = mhc.prepare_weights(fn, norm)
                eps = 1e-5, 1e-5, 1e-6
                expected = mhc.mega_mhc(x, r, post, comb, fn, scale, base, norm, *weights, *eps)
                plan = select(t, is_pr=True)
                stages = (Mock(), Mock()) if t <= 288 else (Mock(),)
                actual = mhc.launch(plan, stages, x, r, post, comb, *weights[:2], scale, base, weights[2], *eps)
                for out, ref in zip(actual, expected):
                    self.assertEqual((out.shape, out.dtype), (ref.shape, ref.dtype))
                    self.assertTrue(out.is_contiguous())
                self.assertIs(stages[0].call_args.args[4], weights[1] if t in (6, 60, 128, 183) else weights[0])
                if t <= 60:
                    self.assertEqual(stages[0].call_args.args[7].shape, (t, 8))
                self.assertEqual(stages[0].call_args.args[5].numel(), (t + plan.extra + plan.tail) * 4 * 4096)
                self.assertEqual(stages[-1].call_args.args[-5:], (1e-5, 1e-5, 1e-6, 2.0, 1e-6))
