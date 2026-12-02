# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""CPU dispatcher contracts, not NPU numerical or ACLGraph validation.

Run with --confcutdir=tests/ut/ops to avoid unrelated NPU fixtures.
"""

import importlib.util
import sys
from enum import Enum
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, call

import pytest
import torch

MODULE_PATH = Path(__file__).resolve().parents[3] / "vllm_ascend/ops/packaged_mla_prolog.py"


def _load_packaged():
    # Reuse one registration across this file and the adapter contract tests.
    name = "vllm_ascend.ops.packaged_mla_prolog"
    if name not in sys.modules:
        spec = importlib.util.spec_from_file_location(name, MODULE_PATH)
        assert spec is not None and spec.loader is not None
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    return sys.modules[name]


@pytest.fixture
def packaged():
    return _load_packaged()


def _inputs(tokens=3, mode=0, device="cpu", cache_width=None):
    def empty(shape, dtype):
        return torch.empty(shape, dtype=dtype, device=device)

    width = 512 if mode == 0 else cache_width or 528
    return dict(
        x=empty((tokens, 1024), torch.float8_e4m3fn),
        wqa=empty((640, 1024), torch.float8_e4m3fn),
        wqb=empty((512, 640), torch.float8_e4m3fn),
        wkva=empty((512, 1024), torch.float8_e4m3fn),
        wkb=empty((2, 256, 512), torch.bfloat16),
        descale_x=empty((tokens, 32), torch.uint8),
        descale_wqa=empty((640, 16, 2), torch.uint8),
        descale_wqb=empty((512, 10, 2), torch.uint8),
        descale_wkva=empty((512, 16, 2), torch.uint8),
        norm_weight_qa=empty((640,), torch.float32),
        norm_weight_kva=empty((512,), torch.float32),
        kv_cache=empty((2, 16, width), torch.bfloat16 if mode == 0 else torch.uint8),
        cache_index=torch.arange(tokens, device=device, dtype=torch.int64),
        norm_eps=1e-6,
        kv_cache_quant_mode=mode,
        return_qr=True,
    )


def _c8_vendor_rows(tokens):
    rows = torch.empty((tokens, 528), dtype=torch.uint8)
    for token in range(tokens):
        rows[token, :512] = (torch.arange(512) + token * 17 + 3) % 256
        scales = torch.tensor([0.5 + token, 1.25 + token, 2.5 + token, 3.75 + token], dtype=torch.float32)
        rows[token, 512:].view(torch.float32).copy_(scales)
    return rows


def _expected_c8_cache(initial, rows, slots):
    expected = initial.clone()
    flat = expected.view(-1, expected.shape[-1])
    for token, slot in enumerate(slots):
        if slot < 0:
            continue
        flat[slot, :512].copy_(rows[token, :512])
        if expected.shape[-1] == 528:
            flat[slot, 512:].copy_(rows[token, 512:])
        else:
            scales = rows[token, 512:].view(torch.float32).repeat_interleave(4).to(torch.bfloat16)
            flat[slot, 512:].view(torch.bfloat16).copy_(scales)
    return expected


def test_schema_declares_only_original_cache_mutation(packaged):
    schema = packaged.quant_mla_prolog._schema
    writes = [arg.name for arg in schema.arguments if arg.alias_info and arg.alias_info.is_write]
    assert writes == ["kv_cache"]
    assert all(result.alias_info is None for result in schema.returns)
    assert torch._C._dispatch_has_kernel_for_dispatch_key("vllm_ascend::quant_mla_prolog", "PrivateUse1")


@pytest.mark.parametrize("tokens", [0, 1, 7])
@pytest.mark.parametrize("mode", [0, 3])
@pytest.mark.parametrize("return_qr", [False, True])
def test_meta_outputs_without_external_import(packaged, monkeypatch, tokens, mode, return_qr):
    loader = Mock(side_effect=AssertionError("fake tracing must not import DSL"))
    monkeypatch.setattr(packaged, "_get_dsl_op", loader)
    inputs = _inputs(tokens, mode, "meta")
    inputs["return_qr"] = return_qr
    outputs = packaged.quant_mla_prolog(**inputs)
    assert [tuple(t.shape) for t in outputs] == [
        (tokens, 2, 512),
        (0,),
        (tokens, 640) if return_qr else (0,),
        (tokens, 20) if return_qr else (0,),
    ]
    assert [t.dtype for t in outputs] == [torch.bfloat16, torch.float32, torch.float8_e4m3fn, torch.uint8]
    assert all(t.device.type == "meta" for t in outputs)
    loader.assert_not_called()


def test_fake_tensor_symbolic_tokens(packaged, monkeypatch):
    from torch._subclasses.fake_tensor import FakeTensorMode
    from torch.fx.experimental.symbolic_shapes import ShapeEnv

    monkeypatch.setattr(packaged, "_get_dsl_op", Mock(side_effect=AssertionError("unexpected DSL import")))
    with FakeTensorMode(shape_env=ShapeEnv()) as mode:
        tokens = mode.shape_env.create_unbacked_symint()
        inputs = _inputs(0)
        inputs["x"] = torch.empty((tokens, 1024), dtype=torch.float8_e4m3fn)
        inputs["descale_x"] = torch.empty((tokens, 32), dtype=torch.uint8)
        inputs["cache_index"] = torch.empty((tokens,), dtype=torch.int64)
        outputs = packaged.quant_mla_prolog(**inputs)
        assert str(outputs[0].shape[0]) == str(tokens)
        assert str(outputs[2].shape[0]) == str(tokens)
        assert outputs[3].dtype == torch.uint8


@pytest.mark.parametrize("mode", [0, 3])
def test_zero_tokens_never_load_vendor(packaged, monkeypatch, mode):
    loader = Mock(side_effect=AssertionError("T0 must not load vendor"))
    monkeypatch.setattr(packaged, "_get_dsl_op", loader)
    outputs = packaged._quant_mla_prolog_impl(**_inputs(0, mode))
    assert outputs[0].shape == (0, 2, 512)
    assert outputs[3].shape == (0, 20)
    loader.assert_not_called()


def test_zero_tokens_544_preserves_cache_without_vendor(packaged, monkeypatch):
    inputs = _inputs(0, 3, cache_width=544)
    inputs["kv_cache"].fill_(23)
    before = inputs["kv_cache"].clone()
    loader = Mock(side_effect=AssertionError("T0 must not load vendor"))
    monkeypatch.setattr(packaged, "_get_dsl_op", loader)
    outputs = packaged._quant_mla_prolog_impl(**inputs)
    assert outputs[0].shape == (0, 2, 512)
    assert torch.equal(inputs["kv_cache"], before)
    loader.assert_not_called()


@pytest.mark.parametrize(
    ("cache_width", "slots"),
    [
        (528, [0, 3, 7, 9]),
        (544, [0, -1, 3, -1]),
        (544, [-1, 0, -1, 3]),
    ],
)
def test_c8_cache_layout_writeback_and_negative_slots(packaged, monkeypatch, cache_width, slots):
    tokens = len(slots)
    inputs = _inputs(tokens, 3, cache_width=cache_width)
    cache = inputs["kv_cache"]
    initial = ((torch.arange(cache.numel()) + 11) % 256).to(torch.uint8).reshape(cache.shape)
    cache.copy_(initial)
    inputs["cache_index"] = torch.tensor(slots, dtype=torch.int64)
    cache_pointer = cache.data_ptr()
    rows = _c8_vendor_rows(tokens)

    def vendor(**kwargs):
        vendor_cache = kwargs["kv_cache"].view(torch.uint8)
        expected_shape = (2, 16, 1, 528) if cache_width == 528 else (1, 16, 1, 528)
        assert tuple(vendor_cache.shape) == expected_shape
        if cache_width == 528:
            assert vendor_cache.data_ptr() == cache_pointer
            assert kwargs["cache_index"] is inputs["cache_index"]
        else:
            assert vendor_cache.data_ptr() != cache_pointer
            assert torch.equal(kwargs["cache_index"], torch.arange(tokens, dtype=torch.int64))
        target_rows = vendor_cache.view(-1, 528)
        for token in range(tokens):
            target_rows[kwargs["cache_index"][token]].copy_(rows[token])
        q, q_scale, qr, qr_scale = packaged._quant_mla_prolog_fake(**inputs)
        return q, q_scale, qr, qr_scale.view(torch.float8_e8m0fnu)

    kernel = Mock(side_effect=vendor)
    monkeypatch.setattr(packaged, "_get_dsl_op", lambda: kernel)
    forbidden_item = Mock(side_effect=AssertionError("cache writeback must not synchronize slots"))
    monkeypatch.setattr(torch.Tensor, "item", forbidden_item)
    write_shapes = []
    index_copy = torch.Tensor.index_copy_

    def tracked_index_copy(target, dim, index, source):
        write_shapes.append((tuple(target.shape), tuple(source.shape)))
        return index_copy(target, dim, index, source)

    monkeypatch.setattr(torch.Tensor, "index_copy_", tracked_index_copy)
    outputs = packaged._quant_mla_prolog_impl(**inputs)

    expected = _expected_c8_cache(initial, rows, slots)
    assert torch.equal(cache, expected)
    assert cache.data_ptr() == cache_pointer
    assert outputs[3].dtype == torch.uint8
    if cache_width == 544:
        assert write_shapes == [((32, 544), (1, 544))] * tokens
    else:
        assert write_shapes == []
    kernel.assert_called_once()
    forbidden_item.assert_not_called()


@pytest.mark.parametrize("mode", [0, 3])
def test_mutating_failure_propagates_without_retry(packaged, monkeypatch, mode):
    inputs = _inputs(mode=mode)
    inputs["kv_cache"].view(torch.uint8).zero_()
    storage = inputs["kv_cache"].untyped_storage().data_ptr()

    def vendor(**kwargs):
        assert kwargs["kv_cache"].untyped_storage().data_ptr() == storage
        kwargs["kv_cache"].view(torch.uint8).fill_(17)
        raise RuntimeError("failed after cache write")

    kernel = Mock(side_effect=vendor)
    monkeypatch.setattr(packaged, "_get_dsl_op", lambda: kernel)
    with pytest.raises(RuntimeError, match="failed after cache write"):
        packaged._quant_mla_prolog_impl(**inputs)
    kernel.assert_called_once()
    assert torch.all(inputs["kv_cache"].view(torch.uint8) == 17)


def test_noncontiguous_cache_rejected_before_vendor(packaged, monkeypatch):
    inputs = _inputs()
    inputs["kv_cache"] = inputs["kv_cache"].transpose(0, 1)
    loader = Mock(side_effect=AssertionError("invalid cache must fail first"))
    monkeypatch.setattr(packaged, "_get_dsl_op", loader)
    with pytest.raises(ValueError, match="contiguous"):
        packaged._quant_mla_prolog_impl(**inputs)
    loader.assert_not_called()


def test_functionalization_rejected_without_cache_copy(packaged):
    inputs = _inputs()
    cache = inputs.pop("kv_cache")

    def forward(cache):
        return packaged.quant_mla_prolog(kv_cache=cache, **inputs)[0]

    with pytest.raises(RuntimeError, match="functionalization with cache clone/copy-back"):
        torch.func.functionalize(forward)(cache)


def test_compile_eager_preserves_cache_write_when_outputs_unused(packaged):
    # A CPU-only stand-in exercises the actual schema/dispatcher, not the vendor.
    # backend=eager tests FX side effects only; it does not establish ACLGraph support.
    inputs = _inputs()
    inputs["kv_cache"].zero_()
    cache = inputs.pop("kv_cache")
    slots = inputs.pop("cache_index")
    pointer = cache.untyped_storage().data_ptr()
    calls = []

    def cpu_impl(*args, **kwargs):
        names = [arg.name for arg in packaged.quant_mla_prolog._schema.arguments]
        values = dict(zip(names, args), **kwargs)
        target = values["kv_cache"]
        calls.append(target.untyped_storage().data_ptr())
        target.view(-1, 512)[values["cache_index"]] = len(calls)
        return packaged._quant_mla_prolog_fake(**values)

    def forward(cache, slots):
        packaged.quant_mla_prolog(kv_cache=cache, cache_index=slots, **inputs)
        return cache.sum()

    library = torch.library.Library("vllm_ascend", "IMPL", "CPU")
    try:
        library.impl("quant_mla_prolog", cpu_impl)
        compiled = torch.compile(forward, backend="eager", fullgraph=True)
        assert compiled(cache, slots).item() == 3 * 512
        assert compiled(cache, slots + 3).item() == 9 * 512
    finally:
        library._destroy()
    assert calls == [pointer, pointer]


@pytest.mark.parametrize("capturing", [False, True])
def test_public_entry_owns_capture_selection(packaged, monkeypatch, capturing):
    # This is an API/dispatch contract stub, not vendor or ACLGraph execution.
    inputs = _inputs()
    routes = []
    monkeypatch.setattr(torch, "npu", Mock(is_current_stream_capturing=Mock(return_value=capturing)), raising=False)
    monkeypatch.setattr(inputs["cache_index"], "cpu", Mock(side_effect=AssertionError("wrapper must not read slots")))

    def public(**kwargs):
        routes.append("graph" if torch.npu.is_current_stream_capturing() else "checked")
        assert kwargs["cache_index"] is inputs["cache_index"]
        assert kwargs["kv_cache"].untyped_storage().data_ptr() == inputs["kv_cache"].untyped_storage().data_ptr()
        assert kwargs["descale_x"].dtype == torch.float8_e8m0fnu
        q, qs, qr, qrs = packaged._quant_mla_prolog_fake(**inputs)
        return q, qs, qr, qrs.view(torch.float8_e8m0fnu)

    loader = Mock(return_value=public)
    monkeypatch.setattr(packaged, "_get_dsl_op", loader)
    result = packaged._quant_mla_prolog_impl(**inputs)
    assert routes == ["graph" if capturing else "checked"]
    assert result[3].dtype == torch.uint8
    loader.assert_called_once()


@pytest.fixture
def dsl_cache(packaged):
    packaged._get_dsl_op.cache_clear()
    yield
    packaged._get_dsl_op.cache_clear()


def test_legacy_public_wheel_has_precedence(packaged, dsl_cache, monkeypatch):
    kernel = Mock()
    loader = Mock(return_value=SimpleNamespace(quant_mla_prolog=kernel))
    monkeypatch.setattr(packaged, "import_module", loader)
    assert packaged._get_dsl_op() is kernel
    loader.assert_called_once_with(packaged.LEGACY_DSL_OP_MODULE)


@pytest.mark.parametrize("qkv_quant_mode", [0, 1])
def test_weekly_public_wrapper_converts_all_mode_enums(packaged, dsl_cache, monkeypatch, qkv_quant_mode):
    class WQrQuantMode(Enum):
        MXFP8 = 1

    class QkvQuantMode(Enum):
        BF16_CACHE = 0
        FP8_CACHE = 1

    class CacheMode(Enum):
        PA_BSND = 0

    class RopeMode(Enum):
        NO_ROPE = 0

    outputs = tuple(object() for _ in range(4))
    operation = Mock(return_value=outputs)
    operation.WQrQuantMode = WQrQuantMode
    operation.QkvQuantMode = QkvQuantMode
    operation.CacheMode = CacheMode
    operation.RopeMode = RopeMode
    module = SimpleNamespace(quant_mla_prolog=operation)
    loader = Mock(side_effect=[ModuleNotFoundError("legacy wheel absent"), module])
    monkeypatch.setattr(packaged, "import_module", loader)
    adapted = packaged._get_dsl_op()
    payload = object()
    result = adapted(
        w_qr_quant_mode=1,
        qkv_quant_mode=qkv_quant_mode,
        cache_mode=0,
        rope_mode=0,
        payload=payload,
    )
    assert result is outputs
    operation.assert_called_once_with(
        w_qr_quant_mode=WQrQuantMode.MXFP8,
        qkv_quant_mode=QkvQuantMode(qkv_quant_mode),
        cache_mode=CacheMode.PA_BSND,
        rope_mode=RopeMode.NO_ROPE,
        payload=payload,
    )
    assert loader.call_args_list == [
        call(packaged.LEGACY_DSL_OP_MODULE),
        call(packaged.WEEKLY_DSL_OP_MODULE),
    ]


def test_missing_both_public_packages_is_actionable(packaged, dsl_cache, monkeypatch):
    loader = Mock(side_effect=ModuleNotFoundError("missing"))
    monkeypatch.setattr(packaged, "import_module", loader)
    with pytest.raises(ImportError, match="cann_ops_transformer"):
        packaged._get_dsl_op()
    assert loader.call_count == 2
