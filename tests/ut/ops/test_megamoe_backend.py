# SPDX-License-Identifier: Apache-2.0
"""CPU-only tests for kernel_config.moe_backend='deep_gemm_mega_moe' W8A8 validation."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace
from typing import Any
from unittest.mock import MagicMock, Mock, patch

import pytest


@pytest.fixture
def selection():
    root = Path(__file__).resolve().parents[3]
    hardware = Mock()
    hardware.supports.return_value = True
    bf16 = object()
    spec = importlib.util.spec_from_file_location(
        "deepinfer_w8a8_validation_under_test", root / "vllm_ascend/ops/fused_moe/deepinfer_megamoe.py"
    )
    assert spec is not None and spec.loader is not None
    adapter: Any = importlib.util.module_from_spec(spec)
    deps = {
        "torch": SimpleNamespace(bfloat16=bf16),
        "torch_npu": MagicMock(),
        "vllm.logger": MagicMock(),
        "vllm_ascend.device.hardware_profile": SimpleNamespace(
            HardwareCapability=SimpleNamespace(CANN_MEGAMOE_MXFP=object()),
            get_current_hardware_profile=lambda: hardware,
        ),
        "vllm_ascend.distributed.parallel_state": MagicMock(),
        "vllm_ascend.third_party.deepgemm": SimpleNamespace(load_deepgemm_for_megamoe=MagicMock()),
    }
    with patch.dict("sys.modules", deps):
        spec.loader.exec_module(adapter)

    vc = SimpleNamespace(
        kernel_config=SimpleNamespace(moe_backend="deep_gemm_mega_moe"),
        model_config=SimpleNamespace(
            architectures=["GlmMoeDsaForCausalLM"],
            hf_config=SimpleNamespace(),
            hf_text_config=SimpleNamespace(),
            dtype=bf16,
            enable_sleep_mode=False,
        ),
        parallel_config=SimpleNamespace(
            tensor_parallel_size=1,
            enable_expert_parallel=True,
            enable_eplb=False,
            expert_placement_strategy="linear",
        ),
        kv_transfer_config=SimpleNamespace(kv_role="kv_producer", kv_connector="MooncakeConnectorV2"),
        lora_config=None,
    )
    return adapter, vc, hardware


@pytest.mark.parametrize(
    "architecture", ["GlmMoeDsaForCausalLM", "Glm5NextForCausalLM", "Glm5NextForConditionalGeneration"]
)
def test_supported_glm_architectures_pass(selection, architecture):
    adapter, vc, _ = selection
    vc.model_config.architectures = [architecture]
    adapter.validate_w8a8_config(vc)


@pytest.mark.parametrize("model_type", ["glm_moe_dsa", "glm5_next", "glm5_next_text"])
def test_supported_glm_hf_model_types_pass(selection, model_type):
    adapter, vc, _ = selection
    vc.model_config.architectures = []
    vc.model_config.hf_text_config.model_type = model_type
    adapter.validate_w8a8_config(vc)


@pytest.mark.parametrize("architecture", ["Glm4MoeForCausalLM", "DeepseekV3ForCausalLM", "UnknownForCausalLM"])
def test_unqualified_architectures_are_defensively_rejected(selection, architecture):
    adapter, vc, _ = selection
    vc.model_config.architectures = [architecture]
    with pytest.raises(ValueError, match="GLM-5.2/5.3 and GLM-5.3-Flash"):
        adapter.validate_w8a8_config(vc)


def test_valid_w8a8_prefill_and_standalone_configs_pass(selection):
    adapter, vc, _ = selection
    adapter.validate_w8a8_config(vc)
    vc.kv_transfer_config = None
    adapter.validate_w8a8_config(vc)


@pytest.mark.parametrize(
    ("section", "field", "value", "match"),
    [
        ("model_config", "dtype", "float16", "BF16"),
        ("model_config", "enable_sleep_mode", True, "sleep mode"),
        ("parallel_config", "tensor_parallel_size", 2, "tensor_parallel_size=1"),
        ("parallel_config", "enable_expert_parallel", False, "enable_expert_parallel=True"),
        ("parallel_config", "enable_eplb", True, "without EPLB"),
        ("parallel_config", "expert_placement_strategy", "round_robin", "linear expert placement"),
        ("kv_transfer_config", "kv_role", "kv_consumer", "prefill or standalone"),
        ("kv_transfer_config", "kv_connector", "DecodeBenchConnector", "prefill or standalone"),
        ("root", "lora_config", object(), "MoE LoRA"),
    ],
)
def test_unsupported_w8a8_configs_fail_fast(selection, section, field, value, match):
    adapter, vc, _ = selection
    target = vc if section == "root" else getattr(vc, section)
    setattr(target, field, value)
    with pytest.raises(ValueError, match=match):
        adapter.validate_w8a8_config(vc)


def test_unsupported_hardware_fails_fast(selection):
    adapter, vc, hardware = selection
    hardware.supports.return_value = False
    with pytest.raises(ValueError, match="Ascend 950 MXFP"):
        adapter.validate_w8a8_config(vc)
