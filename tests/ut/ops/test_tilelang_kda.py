# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project

import importlib.util
import sys
from pathlib import Path
from types import ModuleType, SimpleNamespace
from unittest.mock import Mock

import pytest
import torch


@pytest.fixture
def tilelang_kda(monkeypatch):
    tilelang = ModuleType("tilelang")
    ascend = ModuleType("tilelang.ascend")
    language = ModuleType("tilelang.ascend.language")
    monkeypatch.setitem(sys.modules, "tilelang", tilelang)
    monkeypatch.setitem(sys.modules, "tilelang.ascend", ascend)
    monkeypatch.setitem(sys.modules, "tilelang.ascend.language", language)
    dependencies = {
        "vllm_ascend.ops.tilelang.kda_gate": ("gate_projection_program",),
        "vllm_ascend.ops.tilelang.kda_projection": ("pack_weight", "program"),
        "vllm_ascend.ops.tilelang.kda_recurrent": ("small_batch_program",),
        "vllm_ascend.ops.tilelang.kda_recurrent_simd": ("small_batch_program",),
    }
    for name, attributes in dependencies.items():
        module = ModuleType(name)
        for attribute in attributes:
            setattr(module, attribute, Mock())
        module.pack_weight = lambda weight, n, k: weight
        monkeypatch.setitem(sys.modules, name, module)
    torch_npu = ModuleType("torch_npu")
    torch_npu.npu_format_cast = lambda tensor, fmt: tensor
    monkeypatch.setitem(sys.modules, "torch_npu", torch_npu)
    monkeypatch.setattr(torch.version, "cann", None)
    monkeypatch.setattr(
        torch,
        "npu",
        SimpleNamespace(get_device_name=lambda device: "Ascend950DT_9581"),
        raising=False,
    )
    name = "vllm_ascend.ops.tilelang.kda"
    path = Path(__file__).parents[3] / "vllm_ascend/ops/tilelang/kda.py"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules, name, module)
    spec.loader.exec_module(module)
    return module


def make_layer(*, with_output=True, dtype=torch.bfloat16):
    def linear(*shape):
        return SimpleNamespace(weight=torch.empty(shape, dtype=dtype, device="meta"))

    conv = torch.zeros(1, 8, 3 * 64 * 128, dtype=torch.bfloat16)
    state = torch.zeros(1, 64, 128, 128)
    correction = torch.zeros(1, 64, 6, 128)
    key_gate = torch.zeros(1, 64, 6, 256, dtype=torch.bfloat16)
    layer = SimpleNamespace(
        kv_cache=(conv, state),
        recoverssm_records=SimpleNamespace(correction=correction, key_gate=key_gate),
        _conv_state_dim_first=False,
        _merged_conv_weight=torch.empty(4, 3 * 64 * 128, dtype=torch.bfloat16, device="meta"),
        in_proj_qkvbfg_a=linear(3 * 64 * 128 + 64 + 2 * 128, 4096),
        f_b_proj=linear(64 * 128, 128),
        g_b_proj=linear(64 * 128, 128),
        A_log=torch.zeros(64),
        dt_bias=torch.zeros(64 * 128),
        o_norm=SimpleNamespace(weight=torch.zeros(128, dtype=torch.bfloat16), eps=1e-5),
        kda_lower_bound=-5.0,
    )
    if with_output:
        layer.o_proj = linear(4096, 64 * 128)
    return layer


def test_prefix_skips_output_projection_and_refreshes_in_place(tilelang_kda, monkeypatch):
    layer = make_layer(with_output=False)
    fused = tilelang_kda.WholeKDA(layer, fuse_output=False)
    weights = (fused.win, fused.cw)
    fused.refresh_weights(layer)
    assert weights == (fused.win, fused.cw)

    kernel = Mock()
    compile_hybrid = Mock(return_value=kernel)
    monkeypatch.setattr(tilelang_kda, "compile_hybrid", compile_hybrid)
    hidden = torch.zeros(6, 4096, dtype=torch.bfloat16)
    metadata = torch.ones(3, 1, dtype=torch.int32)
    output = fused(hidden, metadata)

    assert compile_hybrid.call_args.kwargs["fuse_output"] is False
    assert len(kernel.call_args.args) == 17
    assert output.data_ptr() == kernel.call_args.args[12].data_ptr()


def test_full_mode_keeps_original_output_projection_abi(tilelang_kda, monkeypatch):
    fused = tilelang_kda.WholeKDA(make_layer())
    kernel = Mock()
    compile_hybrid = Mock(return_value=kernel)
    monkeypatch.setattr(tilelang_kda, "compile_hybrid", compile_hybrid)
    hidden = torch.zeros(6, 4096, dtype=torch.bfloat16)
    metadata = torch.ones(3, 1, dtype=torch.int32)
    output = fused(hidden, metadata)

    assert compile_hybrid.call_args.kwargs["fuse_output"] is True
    assert len(kernel.call_args.args) == 19
    assert output.data_ptr() == kernel.call_args.args[3].data_ptr()


def test_static_allocate_preserves_benchmark_api(tilelang_kda):
    hidden = torch.empty(6, 4096, dtype=torch.bfloat16)

    assert len(tilelang_kda.WholeKDA.allocate(hidden)) == 5
    assert len(tilelang_kda.WholeKDA.allocate(hidden, fuse_output=False)) == 4


@pytest.mark.parametrize(
    "version,expected",
    [(None, False), ("9.2.1", False), ("9.3.0", True), ("10.0.0", True), ("unknown", False)],
)
def test_cann_version_selects_multikernel_backend(tilelang_kda, version, expected):
    assert tilelang_kda._cann_needs_multikernel(version) is expected


def test_cache_layout_selects_record_addressing(tilelang_kda):
    current = tilelang_kda.WholeKDA(make_layer())
    assert current.compact_records

    layer = make_layer()
    records = layer.recoverssm_records
    layer.kv_cache = (*layer.kv_cache, records.correction, records.key_gate)
    legacy = tilelang_kda.WholeKDA(layer)
    assert not legacy.compact_records


def test_projection_weights_must_be_bf16(tilelang_kda):
    with pytest.raises(ValueError, match="BF16 projection weights"):
        tilelang_kda.WholeKDA(make_layer(with_output=False, dtype=torch.int8), fuse_output=False)


def test_multikernel_uses_packed_gates_for_multiple_requests(tilelang_kda, monkeypatch):
    monkeypatch.setattr(torch.version, "cann", "9.3.0")
    fused = tilelang_kda.WholeKDA(make_layer(with_output=False), fuse_output=False)
    assert not hasattr(fused, "win")
    kernel = Mock()
    compile_middle = Mock(return_value=kernel)
    monkeypatch.setattr(tilelang_kda, "compile_middle", compile_middle)
    monkeypatch.setattr(
        torch.nn.functional,
        "linear",
        lambda value, weight: value.new_empty((value.shape[0], weight.shape[0])),
    )
    hidden = torch.zeros(12, 4096, dtype=torch.bfloat16)
    metadata = torch.ones(3, 2, dtype=torch.int32)
    workspace = fused.allocate(hidden, fuse_output=False)

    fused(hidden, metadata, workspace)

    assert compile_middle.call_args.args[4] is False
    gate_f, gate_g = kernel.call_args.args[1:3]
    assert gate_f.shape == gate_g.shape == (12, 64 * 128)
    assert gate_f.data_ptr() == workspace[-2].data_ptr()
    assert gate_g.data_ptr() == workspace[-1].data_ptr()

    large_hidden = torch.zeros(96, 4096, dtype=torch.bfloat16)
    large_metadata = torch.ones(3, 16, dtype=torch.int32)
    fused(large_hidden, large_metadata)
    assert compile_middle.call_args.args[5] is False


def test_middle_uses_inline_gates_only_for_one_request(tilelang_kda, monkeypatch):
    class JITKernel:
        def __init__(self, *args, **kwargs):
            pass

        def _compile_artifact(self, *args, **kwargs):
            return SimpleNamespace(kernel_source="void main_kernel() {}\n")

    jit = ModuleType("tilelang.jit")
    kernel_module = ModuleType("tilelang.jit.kernel")
    kernel_module.JITKernel = JITKernel
    monkeypatch.setitem(sys.modules, "tilelang.jit", jit)
    monkeypatch.setitem(sys.modules, "tilelang.jit.kernel", kernel_module)
    tilelang_kda.compile_middle.cache_clear()
    layout = (8, 8, 8192, 768, 1536)

    tilelang_kda.compile_middle(1e-5, -5.0, layout, 96, False, False, True)
    kernel = tilelang_kda.compile_middle(1e-5, -5.0, layout, 6, True, False, True)

    assert [call.kwargs["batch_gates"] for call in tilelang_kda.small_batch_program.call_args_list] == [True, False]
    assert kernel._compile_artifact().kernel_source.endswith("  asc_sync_pipe(PIPE_ALL);\n}\n")
