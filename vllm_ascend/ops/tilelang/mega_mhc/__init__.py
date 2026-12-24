# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""GLM-5.3-Flash BF16 post-mix, projection, Sinkhorn and input RMSNorm."""

from functools import cache

import torch
from vllm.logger import logger
from vllm.v1.worker.workspace import current_workspace_manager, is_workspace_manager_initialized

from vllm_ascend.ops.tilelang.ascend_jit_warmup import AscendTileLangJitKernel

from .schedule import Plan, select

Key = tuple[str, tuple[int, ...]]


def _programs(key: Key):
    from . import balanced, bands, double, dynamic, epilogue, planes, projection, single

    name, args = key
    if name in ("split", "parallel", "row", "packed"):
        m, k, batch = args
        if name == "parallel":
            return projection.row_program(k, m, packed=True), epilogue.parallel_program(k, m, 20)
        if name == "split":
            return projection.split_program(k, m), epilogue.split_epilogue(k, m, 20)
        return projection.row_program(k, m, packed=name == "packed"), epilogue.epilogue_program(k, m, 20, batch)
    if name in ("paired", "bands", "repeated", "edge"):
        return (bands.band_program(name, *args, 20),)
    if name in ("dynamic", "pulse"):
        return (dynamic.grid_program(*args, 20, full=name == "pulse"),)
    if name == "retain":
        import tilelang.ascend.language as T

        tokens = T.dynamic("tokens")
        return (planes.cann_wave_program(tokens, tokens // 1024, 20),)
    build = {
        "single": single.cann_wave_program,
        "balanced": balanced.cann_wave_program,
        "double": double.double_program,
        "partial": double.double_program,
        "planes": planes.grid_program,
    }[name]
    return (build(*args, 20),)


class MegaMHC(AscendTileLangJitKernel[Key]):
    """Compile explicit mixed PrimFuncs once per worker and per schedule."""

    def __init__(self, *, is_pr: bool = False):
        super().__init__()
        self.is_pr = is_pr

    def get_warmup_keys(self, sizes):
        return sorted({(p.kernel, p.args) for t in sizes if (p := select(t, is_pr=self.is_pr)) is not None})

    def warmup_inputs(self, key):
        return {}

    def compile(self, key: Key):
        if key in self._compiled_cache:
            return
        import tilelang

        self._check_device()
        self._compiled_cache[key] = tuple(
            tilelang.compile(p, target="ascend", execution_backend="tvm_ffi") for p in _programs(key)
        )

    def executor(self, plan: Plan):
        # A miss must not trigger device initialization or compilation.
        programs = self._compiled_cache.get((plan.kernel, plan.args))
        if programs is not None:
            self._check_device()
        return programs


@cache
def kernel(device: torch.device):
    name = torch.npu.get_device_name(device.index).upper().replace(" ", "")
    return MegaMHC(is_pr=name.startswith(("ASCEND950PR", "950PR")))


def workspace(device):
    # Reuse only scratch space. Outputs live until the next layer consumes them.
    def allocate():
        return torch.empty(2 * 3072 * 32 + 16 * 2 * 24, device=device, dtype=torch.float32)

    if is_workspace_manager_initialized():
        return current_workspace_manager().get_persistent_resource(("mega_mhc", device), allocate)
    return allocate()


def launch(plan, programs, x, residual, post, comb, weight, packed, scale, base, gamma, norm_eps, rms_eps, hc_eps):
    tokens = x.shape[0]
    rows = tokens + plan.extra
    new_residual = residual.new_empty((rows + plan.prefix + plan.tail, 4, 4096))
    if plan.prefix:
        new_residual = new_residual[plan.prefix :]
    new_post = post.new_empty((rows, 4, 1))
    new_comb = comb.new_empty((rows, 4, 4))
    output = x.new_empty((rows, 4096))
    destination = new_residual.view(plan.planes, -1, 4, 4096) if plan.planes > 1 else new_residual
    fn = packed if plan.kernel in ("parallel", "packed") else weight
    inputs = x, residual, post.view(tokens, 4), comb, fn, destination
    ep = scale, base, gamma, new_post.view(rows, 4), new_comb, output, norm_eps, rms_eps, hc_eps, 2.0, hc_eps
    if len(programs) == 2:
        m, k, _ = plan.args
        padded = (tokens + m - 1) // m * m
        temp = workspace(x.device)
        count = max(2, k) * padded * 32
        mm = temp[:count].view(max(2, k), padded, 32)
        shape = (2 * k, tokens) if plan.kernel == "split" else (tokens, 2 * k)
        rms = temp[count : count + tokens * 2 * k].view(shape)
        programs[0](*inputs, mm, rms)
        programs[1](new_residual, mm, rms, *ep)
    elif plan.scratch:
        mm = workspace(x.device)[: 2 * plan.scratch * 32].view(2, plan.scratch, 32)
        programs[0](*inputs, mm, *ep)
    else:
        programs[0](*inputs, *ep)
    if not plan.extra and not plan.tail:
        return new_residual, new_post, new_comb, output
    return new_residual[:tokens], new_post[:tokens], new_comb[:tokens], output[:tokens]


def prepare_weights(fn: torch.Tensor, norm: torch.Tensor):
    weight = torch.nn.functional.pad(fn.detach(), (0, 0, 0, 8)).bfloat16().contiguous()
    packed = weight.view(32, 4, 16, 256).permute(2, 0, 1, 3).reshape(16, 32, 1024).contiguous()
    return weight, packed, norm.detach().to(torch.float32, copy=True).contiguous()


def eligible(x, residual, post, comb, scale, base):
    t = x.shape[0]
    return (
        x.device.type == "npu"
        and x.dtype == residual.dtype == torch.bfloat16
        and x.shape == (t, 4096)
        and residual.shape == (t, 4, 4096)
        and post.shape == (t, 4, 1)
        and comb.shape == (t, 4, 4)
        and scale.shape == (3,)
        and base.shape == (24,)
        and post.dtype == comb.dtype == scale.dtype == base.dtype == torch.float32
        and all(v.is_contiguous() and v.device == x.device for v in (x, residual, post, comb, scale, base))
    )


@cache
def _fused_cann():
    # Older plugin builds only expose separate Post and Pre bindings.
    ops = torch.ops._C_ascend
    if hasattr(ops, "npu_mega_mhc") and hasattr(ops, "is_mega_mhc_available") and ops.is_mega_mhc_available():
        return ops.npu_mega_mhc
    return None


def _mega_mhc(
    x: torch.Tensor,
    residual: torch.Tensor,
    post: torch.Tensor,
    comb: torch.Tensor,
    fn: torch.Tensor,
    scale: torch.Tensor,
    base: torch.Tensor,
    norm: torch.Tensor,
    weight: torch.Tensor,
    packed: torch.Tensor,
    gamma: torch.Tensor,
    norm_eps: float,
    rms_eps: float,
    hc_eps: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep dynamic T dispatch inside a single opaque graph node."""
    owner = kernel(x.device)
    plan = select(x.shape[0], is_pr=owner.is_pr)
    programs = owner.executor(plan) if plan is not None else None
    if programs is not None:
        if eligible(x, residual, post, comb, scale, base):
            logger.info_once("Running TileLang megaMHC for GLM-5.3-Flash")
            return launch(
                plan, programs, x, residual, post, comb, weight, packed, scale, base, gamma, norm_eps, rms_eps, hc_eps
            )
    elif x.dtype == residual.dtype == torch.bfloat16 and fn.dtype == torch.float32:
        fused = _fused_cann()
        if fused is not None:
            return fused(x, residual, post, comb, fn, scale, base, gamma, 4, 20, norm_eps, rms_eps, hc_eps, 2.0)
    import torch_npu

    r = torch.ops._C_ascend.npu_hc_post(
        x.unsqueeze(0), residual.unsqueeze(0), post.squeeze(-1).unsqueeze(0), comb.unsqueeze(0)
    ).squeeze(0)
    y, p, c = torch.ops._C_ascend.npu_hc_pre_v2(r, fn, scale, base, 4, 20, rms_eps, hc_eps)
    return r, p.unsqueeze(-1), c, torch_npu.npu_rms_norm(y, norm, epsilon=norm_eps)[0]


def _fake(x, residual, post, comb, fn, scale, base, norm, weight, packed, gamma, norm_eps, rms_eps, hc_eps):
    return tuple(torch.empty_like(t, memory_format=torch.contiguous_format) for t in (residual, post, comb, x))


# Register directly to avoid the per-call Python custom_op wrappers on eager
# prefill. Keep an opaque graph node and the same functional schema.
_LIB = torch.library.Library("vllm_ascend", "FRAGMENT")
_LIB.define("tilelang_mega_mhc" + torch.library.infer_schema(_mega_mhc, mutates_args=()))
_LIB.impl("tilelang_mega_mhc", _mega_mhc, "PrivateUse1")
torch.library.register_fake("vllm_ascend::tilelang_mega_mhc", _fake, lib=_LIB)
mega_mhc = torch.ops.vllm_ascend.tilelang_mega_mhc.default


def warmup_sizes(vllm_config):
    config = vllm_config.compilation_config
    sizes = set(config.cudagraph_capture_sizes or ())
    sizes.update(t for t in config.compile_sizes or () if isinstance(t, int))
    if _fused_cann() is None:
        sizes.add(vllm_config.scheduler_config.max_num_batched_tokens)
    tp = vllm_config.parallel_config.tensor_parallel_size
    sizes.update((t + tp - 1) // tp for t in tuple(sizes))
    return sorted(sizes)


def initialize(vllm_config) -> bool:
    """Register graph buckets once during model construction, before capture."""
    device = torch.device("npu", torch.npu.current_device())
    if torch.npu.get_device_properties(device).cube_core_num != 32:
        return False
    kernel(device).register_warmup(warmup_sizes(vllm_config))
    if is_workspace_manager_initialized():
        workspace(device)
    return True


@torch.no_grad()
def refresh_weights(layer):
    """Keep stable graph addresses on weight reload. Exclude caches from checkpoints."""
    for side, norm in (("attn", layer.input_layernorm), ("ffn", layer.post_attention_layernorm)):
        fn = getattr(layer, f"hc_{side}_fn")
        tensors = prepare_weights(fn, norm.weight)
        for name, tensor in zip(("weight", "packed", "gamma"), tensors):
            key = f"_mhc_{side}_{name}"
            if hasattr(layer, key):
                getattr(layer, key).copy_(tensor)
            else:
                layer.register_buffer(key, tensor, persistent=False)
