# SPDX-License-Identifier: Apache-2.0
"""CPU checks for rejecting unsupported calls before launching device kernels."""

import ast
import importlib.util
import os
import tempfile
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, patch

import torch


class TestDeepInferMegaMoEGuards(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location(
            "deepinfer_adapter_under_test", root / "vllm_ascend/ops/fused_moe/deepinfer_megamoe.py"
        )
        assert spec is not None and spec.loader is not None
        self.deep_gemm = MagicMock()
        self.torch = MagicMock()
        self.torch.npu.get_device_properties.return_value.cube_core_num = 32
        self.hardware = MagicMock()
        self.hardware.supports.return_value = True
        dependencies = {
            "torch": self.torch,
            "vllm.logger": MagicMock(),
            "torch_npu": MagicMock(),
            "vllm_ascend.device.hardware_profile": SimpleNamespace(
                HardwareCapability=SimpleNamespace(CANN_MEGAMOE_MXFP=object()),
                get_current_hardware_profile=lambda: self.hardware,
            ),
            "vllm_ascend.distributed.parallel_state": MagicMock(),
            "vllm_ascend.third_party.deepgemm": SimpleNamespace(
                load_deepgemm_for_megamoe=MagicMock(return_value=self.deep_gemm)
            ),
        }
        self.adapter: Any = importlib.util.module_from_spec(spec)
        with patch.dict("sys.modules", dependencies):
            spec.loader.exec_module(self.adapter)
        self.dispatcher = SimpleNamespace(max_num_tokens_per_rank=16, ep_world_size=8)
        self.weights = SimpleNamespace(shared_w1=None)
        self.inp = SimpleNamespace(
            layer=SimpleNamespace(deepinfer_moe_shape=(2, 1024, 1024)),
            dynamic_eplb=False,
            activation="silu",
            routing=SimpleNamespace(apply_router_weight_on_input=False),
            hidden_states=SimpleNamespace(dtype=self.torch.bfloat16, shape=(17, 1024)),
            topk_ids=SimpleNamespace(shape=(17, 2)),
        )

    def run_rejected(self, exception, message):
        with self.assertRaisesRegex(exception, message):
            self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.deep_gemm.fp8_fp4_mega_moe.assert_not_called()

    def test_dynamic_eplb_cannot_use_contiguous_expert_layout(self):
        self.inp.dynamic_eplb = True
        self.run_rejected(ValueError, "dynamic EPLB")

    def test_input_router_weighting_is_not_silently_reinterpreted(self):
        self.inp.routing.apply_router_weight_on_input = True
        self.run_rejected(ValueError, "output router weighting")

    def test_untransformed_weights_never_reach_kernel(self):
        del self.inp.layer.deepinfer_moe_shape
        self.run_rejected(RuntimeError, "transformed before inference")

    def test_capacity_overflow_never_launches_kernel(self):
        self.run_rejected(ValueError, "17 tokens; registered capacity is 16")

    def test_cross_layer_configuration_change_is_rejected(self):
        self.dispatcher.deepinfer_symm_buffer = object()
        self.dispatcher.deepinfer_buffer_shape = (16, 16, 2, 1024, 2048, 0)
        self.run_rejected(ValueError, "same registered buffer configuration")

    def test_unsupported_cube_count_rejected_before_packing(self):
        self.torch.npu.get_device_properties.return_value.cube_core_num = 36
        with self.assertRaisesRegex(ValueError, "32 Cube cores"):
            self.adapter.prepare_weights(SimpleNamespace())
        self.deep_gemm.transform_weights_for_mega_moe.assert_not_called()

    def test_fp4_routed_weights_cannot_enter_w8a8_transformation(self):
        layer = SimpleNamespace(
            w13_weight=SimpleNamespace(data=SimpleNamespace(dtype=object(), ndim=3)),
            w13_weight_scale=SimpleNamespace(data=object()),
        )
        with self.assertRaisesRegex(ValueError, "MXFP8 routed weights"):
            self.adapter.prepare_weights(layer)
        self.deep_gemm.transform_weights_for_mega_moe.assert_not_called()

    def test_invalid_topk_rejected_before_allocating_a_buffer(self):
        for k in (0, 32):
            with self.subTest(top_k=k):
                self.inp.topk_ids.shape = (17, k)
                self.run_rejected(ValueError, "top-k")
        self.deep_gemm.SymmBuffer.assert_not_called()

    def test_already_packed_weights_are_not_repacked(self):
        self.adapter.prepare_weights(self.inp.layer)
        self.deep_gemm.transform_weights_for_mega_moe.assert_not_called()

    def test_flash_ep8_checkpoint_layout(self):
        # Exercise the complete shard and scale strides without allocating 900 MiB.
        self.adapter.torch = torch
        self.adapter.get_mc2_group.return_value.world_size = 8
        text = SimpleNamespace(
            model_type="glm5_next_text",
            n_routed_experts=288,
            hidden_size=4096,
            moe_intermediate_size=2048,
            num_experts_per_tok=8,
            n_shared_experts=1,
        )
        config = SimpleNamespace(model_config=SimpleNamespace(hf_text_config=text, dtype=torch.bfloat16))
        layer = SimpleNamespace()
        for prefix, shape in (("w13", (36, 4096, 4096)), ("w2", (36, 4096, 2048))):
            weight = torch.empty(shape, device="meta", dtype=torch.float8_e4m3fn)
            scale = torch.empty((*shape[:2], shape[2] // 32), device="meta", dtype=torch.uint8)
            setattr(layer, prefix + "_weight", torch.nn.Parameter(weight, requires_grad=False))
            setattr(layer, prefix + "_weight_scale", torch.nn.Parameter(scale, requires_grad=False))
        transform = self.deep_gemm.transform_weights_for_mega_moe
        transform.side_effect = lambda *pairs: pairs
        with patch.object(torch, "npu", self.torch.npu, create=True):
            text.n_routed_experts = 256
            with self.assertRaisesRegex(ValueError, "EP=8"):
                self.adapter.prepare_weights(layer, config)
            transform.assert_not_called()
            text.n_routed_experts = 288
            self.adapter.prepare_weights(layer, config)
        self.assertEqual(layer.deepinfer_moe_shape, (36, 4096, 2048))
        self.assertEqual(layer.deepinfer_w13_scale.shape, (36, 4096, 64))
        self.assertEqual(layer.deepinfer_w2_scale.shape, (36, 4096, 32))
        self.assertEqual(len(layer.cann_mega_moe_w2_weight_list), 36)

    def test_flash_router_scale_applied_exactly_once_with_shared_expert(self):
        self.adapter.torch = torch
        self.inp.layer.deepinfer_moe_shape = (36, 4096, 2048)
        self.inp.layer.mega_moe_activation_kwargs = {"activation_clamp": 10.0}
        self.inp.layer.routed_scaling_factor = 2.5
        self.inp.layer.deepinfer_shared_weights = ((torch.empty((16, 256, 4096), device="meta"), None), (None, None))
        self.weights.shared_w1 = [object()]
        for name in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
            setattr(self.inp.layer, "deepinfer_" + name, object())
        self.inp.hidden_states = torch.ones((2, 4096), dtype=torch.bfloat16)
        self.inp.topk_ids = torch.arange(16).reshape(2, 8)
        self.adapter.torch_npu.npu_dynamic_mx_quant.return_value = (
            torch.zeros((2, 4096), dtype=torch.float8_e4m3fn),
            torch.zeros((2, 128), dtype=torch.uint8),
        )
        buffer = self.deep_gemm.SymmBuffer.return_value
        buffer.topk_weights = torch.empty((16, 8))
        for fold in (1.0, 2.5):
            self.inp.layer.ascend_megamoe_fold_scale = fold
            self.inp.topk_weights = torch.full((2, 8), 2.5 / (8 * fold))
            self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
            torch.testing.assert_close(buffer.topk_weights[:2].sum(-1), torch.full((2,), 2.5))
        self.assertEqual(self.dispatcher.deepinfer_buffer_shape, (288, 16, 8, 4096, 2048, 1))
        self.deep_gemm.SymmBuffer.assert_called_once()
        self.assertEqual(self.deep_gemm.fp8_fp4_mega_moe.call_args.kwargs["activation_clamp"], 10.0)

    def test_failed_transform_does_not_mark_layer_as_packed(self):
        layer = SimpleNamespace()
        self.adapter.torch = torch
        for name, shape in (("w13", (2, 2048, 1024)), ("w2", (2, 1024, 1024))):
            weight = torch.empty(shape, device="meta", dtype=torch.float8_e4m3fn)
            setattr(layer, name + "_weight", SimpleNamespace(data=weight))
            scale = torch.empty((*shape[:2], shape[2] // 32), device="meta", dtype=torch.uint8)
            setattr(layer, name + "_weight_scale", SimpleNamespace(data=scale))
        self.deep_gemm.transform_weights_for_mega_moe.side_effect = RuntimeError("transform failed")
        with (
            patch.object(torch, "npu", self.torch.npu, create=True),
            self.assertRaisesRegex(RuntimeError, "transform failed"),
        ):
            self.adapter.prepare_weights(layer)
        self.assertFalse(hasattr(layer, "deepinfer_moe_shape"))

    def test_empty_rank_still_participates_in_collective_and_reads_counts(self):
        self.inp.hidden_states.shape = (0, 1024)
        self.inp.topk_ids.shape = (0, 2)
        self.inp.topk_weights = MagicMock()
        self.inp.layer.mega_moe_activation_kwargs = {"activation_clamp": 7.0}
        for name in ("w13_weight", "w13_scale", "w2_weight", "w2_scale"):
            setattr(self.inp.layer, "deepinfer_" + name, object())
        buffer = self.deep_gemm.SymmBuffer.return_value
        # Counts can be nonzero even though this rank has no local input.
        remote_counts = object()
        buffer.expert_recv_count.sum.return_value = remote_counts
        output, counts = self.adapter.run_megamoe(self.dispatcher, self.inp, self.weights)
        self.adapter.torch_npu.npu_dynamic_mx_quant.assert_not_called()
        self.deep_gemm.fp8_fp4_mega_moe.assert_called_once()
        self.assertIs(self.deep_gemm.fp8_fp4_mega_moe.call_args.args[3], buffer)
        self.assertIs(self.deep_gemm.fp8_fp4_mega_moe.call_args.kwargs["cann_compatible"], True)
        self.assertEqual(self.deep_gemm.fp8_fp4_mega_moe.call_args.kwargs["activation_clamp"], 7.0)
        self.inp.topk_weights.to.assert_called_once_with(self.torch.float32)
        self.assertIs(output, self.torch.empty_like.return_value)
        self.assertIs(counts, remote_counts)
        buffer.expert_recv_count.sum.assert_called_once_with(dim=0, dtype=self.torch.int64)


class TestLoadDeepGemmForMegaMoE(unittest.TestCase):
    def setUp(self):
        root = Path(__file__).resolve().parents[3]
        spec = importlib.util.spec_from_file_location(
            "deepgemm_loader_under_test", root / "vllm_ascend/third_party/deepgemm.py"
        )
        assert spec is not None and spec.loader is not None
        self.loader: Any = importlib.util.module_from_spec(spec)
        dependencies = {
            "torch": MagicMock(),
            "torch_npu": MagicMock(),
            "vllm": SimpleNamespace(envs=SimpleNamespace(VLLM_CACHE_ROOT="/tmp/vllm-cache")),
            "vllm.logger": SimpleNamespace(logger=MagicMock()),
            "vllm_ascend.device.hardware_profile": SimpleNamespace(
                HardwareCapability=MagicMock(),
                get_current_hardware_profile=MagicMock(),
            ),
        }
        with patch.dict("sys.modules", dependencies):
            spec.loader.exec_module(self.loader)
        self.deps = dependencies
        self.package = "vllm_ascend.third_party.deep_gemm"
        self.bundled = SimpleNamespace(
            __version__="0.1.6+w8a8",
            __file__="/opt/vllm_ascend/third_party/deep_gemm/__init__.py",
            fp8_fp4_mega_moe=lambda *args, cann_compatible=False: None,
            _C=SimpleNamespace(fp8_fp4_mega_moe=SimpleNamespace(__doc__="cann_compatible: bool = False")),
        )
        stack = ExitStack()
        self.addCleanup(stack.close)
        stack.enter_context(patch.dict("sys.modules", {**dependencies, "deep_gemm": object()}))
        stack.enter_context(patch.dict(os.environ, {"DG_JIT_CACHE_DIR": "/tmp/writable"}))
        self.find = stack.enter_context(patch.object(self.loader, "find_spec", return_value=object()))
        self.load = stack.enter_context(patch.object(self.loader, "import_module", return_value=self.bundled))

    def test_missing_bundle_does_not_fall_back_to_external_wheel(self):
        self.find.return_value = None
        with self.assertRaisesRegex(RuntimeError, "A5 wheel"):
            self.loader.load_deepgemm_for_megamoe()
        self.find.assert_called_once_with(self.package)
        self.load.assert_not_called()

    def test_rejects_old_python_wrapper(self):
        self.bundled.fp8_fp4_mega_moe = lambda *args: None
        with self.assertRaisesRegex(RuntimeError, "cann_compatible"):
            self.loader.load_deepgemm_for_megamoe()

    def test_rejects_python_only_patch_with_old_native_extension(self):
        self.bundled._C.fp8_fp4_mega_moe.__doc__ = "fp8_fp4_mega_moe(output, w1, w2, buf)"
        with self.assertRaisesRegex(RuntimeError, "cann_compatible"):
            self.loader.load_deepgemm_for_megamoe()

    def test_external_module_can_already_be_loaded(self):
        for _ in range(2):
            self.assertIs(self.loader.load_deepgemm_for_megamoe(), self.bundled)
        self.load.assert_called_once_with(self.package)
        self.assertEqual(os.environ["DG_JIT_CACHE_DIR"], "/tmp/writable")

    def test_respects_operator_cache_paths(self):
        paths = os.pathsep.join(("/tmp/writable", "/opt/read_only"))
        for key in ("DG_JIT_CACHE_DIR", "DJ_JIT_CACHE_DIR"):
            with self.subTest(key=key), patch.dict(os.environ, {key: paths}, clear=True):
                self.loader.load_deepgemm_for_megamoe.cache_clear()
                self.loader.load_deepgemm_for_megamoe()
                self.assertEqual(os.environ["DG_JIT_CACHE_DIR"], paths)

    def test_default_cache_is_writable(self):
        with tempfile.TemporaryDirectory() as root, patch.dict(os.environ, {}, clear=True):
            self.deps["vllm"].envs.VLLM_CACHE_ROOT = root
            self.loader.load_deepgemm_for_megamoe()
            self.assertTrue(Path(os.environ["DG_JIT_CACHE_DIR"]).is_dir())


class TestDeepInferWeightPreparationIntegration(unittest.TestCase):
    def setUp(self):
        # Execute the real entry point without importing the NPU quantization stack.
        source = Path(__file__).resolve().parents[3] / "vllm_ascend/quantization/methods/w8a8/w8a8_mxfp8.py"
        tree = ast.parse(source.read_text(encoding="utf-8"))
        cls = next(
            node
            for node in tree.body
            if isinstance(node, ast.ClassDef) and node.name == "AscendW8A8MXFP8DynamicFusedMoEMethod"
        )
        method = next(
            node
            for node in cls.body
            if isinstance(node, ast.FunctionDef) and node.name == "process_weights_after_loading"
        )
        self.vllm_config = SimpleNamespace(
            kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"), model_config=object()
        )
        self.deepgemm_requested = True
        self.dependencies: dict[str, Any] = {
            "DynamicMXQuantScaleAlg": SimpleNamespace(MAX_EXPONENT=0),
            "get_current_vllm_config": MagicMock(return_value=self.vllm_config),
            "is_deepgemm_mega_moe_requested": lambda vc=None: self.deepgemm_requested,
            "use_cann_megamoe": MagicMock(return_value=True),
            "is_internal_npu_format": MagicMock(return_value=True),
            "can_use_gmm_swiglu_oai_mx_quant": MagicMock(return_value=True),
        }
        exec(compile(ast.Module(body=[method], type_ignores=[]), str(source), "exec"), self.dependencies)
        self.process_weights = self.dependencies["process_weights_after_loading"]
        self.method = SimpleNamespace(
            use_expert_weight_list=False,
            _process_batched_weights=MagicMock(),
            group_size=32,
            _dynamic_mx_quant_scale_alg=0,
        )
        self.layer = SimpleNamespace(
            **{
                name: SimpleNamespace(data=SimpleNamespace(shape=(2, 1024, 1024)), shape=(2, 1024, 1024))
                for name in ("w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale")
            }
        )

    def test_deepinfer_weights_are_prepared_once_before_other_paths(self):
        adapter = MagicMock()
        with patch.dict("sys.modules", {"vllm_ascend.ops.fused_moe.deepinfer_megamoe": adapter}):
            self.process_weights(self.method, self.layer)
            self.process_weights(self.method, self.layer)
        adapter.prepare_weights.assert_called_once_with(self.layer, self.vllm_config)
        self.method._process_batched_weights.assert_not_called()
        self.dependencies["can_use_gmm_swiglu_oai_mx_quant"].assert_not_called()
        self.assertTrue(self.layer._already_called_process_weights_after_loading)

    def test_incompatible_quantization_rejected_before_packing(self):
        adapter = MagicMock()
        with patch.dict("sys.modules", {"vllm_ascend.ops.fused_moe.deepinfer_megamoe": adapter}):
            for group_size, scale_alg in ((64, 0), (32, 1)):
                self.method.group_size = group_size
                self.method._dynamic_mx_quant_scale_alg = scale_alg
                with self.assertRaisesRegex(ValueError, "MAX_EXPONENT"):
                    self.process_weights(self.method, self.layer)
        adapter.prepare_weights.assert_not_called()

    def test_explicit_backend_cannot_silently_fall_back_or_select_pod(self):
        adapter = MagicMock()
        with patch.dict("sys.modules", {"vllm_ascend.ops.fused_moe.deepinfer_megamoe": adapter}):
            self.dependencies["use_cann_megamoe"].return_value = False
            with self.assertRaisesRegex(ValueError, "cann_ops_transformer"):
                self.process_weights(self.method, self.layer)
            self.vllm_config.kernel_config.moe_backend = "deep_gemm_mega_moe_opt"
            with self.assertRaisesRegex(ValueError, "FP4"):
                self.process_weights(self.method, self.layer)
        self.method._process_batched_weights.assert_not_called()
        adapter.prepare_weights.assert_not_called()

    def test_non_megamoe_path_retains_upstream_swiglu_config(self):
        self.deepgemm_requested = False
        self.dependencies["use_cann_megamoe"].return_value = False
        self.process_weights(self.method, self.layer)
        self.method._process_batched_weights.assert_called_once_with(self.layer)
        self.dependencies["can_use_gmm_swiglu_oai_mx_quant"].assert_called_once_with(self.vllm_config, n=1024, k=1024)
        self.assertTrue(self.method._swiglu_oai_weight_ready)
        self.assertTrue(self.layer._already_called_process_weights_after_loading)

    def test_non_glm_draft_keeps_existing_weight_layout(self):
        adapter = MagicMock()
        adapter.is_glm_mxfp8_target.return_value = False
        self.dependencies["use_cann_megamoe"].return_value = False
        with patch.dict("sys.modules", {"vllm_ascend.ops.fused_moe.deepinfer_megamoe": adapter}):
            self.process_weights(self.method, self.layer)
        self.method._process_batched_weights.assert_called_once_with(self.layer)
        adapter.prepare_weights.assert_not_called()


if __name__ == "__main__":
    unittest.main()
