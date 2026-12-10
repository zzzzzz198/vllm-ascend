# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
"""Launcher for CPU-prepared KDA Chunk32 metadata."""

from functools import cache
from importlib.metadata import PackageNotFoundError, version

import torch

KDA_FUSED_CHUNK_SIZE = 32
KDA_FUSED_HEAD_DIM = 128
_PREPARED_METADATA_WHEEL = "26.11.0.dev20261210+f7a61ae"


@cache
def _prepared_launcher():
    try:
        if version("flash-linear-attention-npu-a5") != _PREPARED_METADATA_WHEEL:
            return None
        from fla_npu.ops.ascendc import _get_direct_op, _stable
    except (ImportError, PackageNotFoundError):
        return None

    # The public FLA entry point regenerates and validates the sequence-major
    # indices on each call. The paged prefill metadata has already built them.
    # Keep the private ABI confined to the verified wheel until FLA exposes a
    # public prepared-metadata entry point.
    name = "npu_chunk_kda_fwd"
    _get_direct_op(name)
    return _stable._op(name).default, _stable._current_stream_ptr, _stable._char_code(name, "layout", "BSND")


def try_prepared_chunk32(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    gate: torch.Tensor,
    beta: torch.Tensor,
    initial_state: torch.Tensor,
    metadata: tuple[torch.Tensor, torch.Tensor],
    a_log: torch.Tensor,
    dt_bias: torch.Tensor,
    lower_bound: float,
) -> tuple[torch.Tensor, torch.Tensor] | None:
    """Launch the inference-only Chunk32 ABI with a temporary K-first state."""
    if q.device.type != "npu" or not torch.is_inference_mode_enabled():
        return None
    launcher = _prepared_launcher()
    if launcher is None:
        return None
    op, stream, layout = launcher
    cu_seqlens, chunk_indices = metadata
    # FLA's stream accessor preserves torch_npu task-queue ordering. The
    # input state is a freshly gathered buffer owned by this inference call.
    output, final_state, *_ = op(
        q,
        k,
        v,
        gate,
        beta,
        A_log=a_log,
        dt_bias=dt_bias,
        initial_state=initial_state,
        cu_seqlens=cu_seqlens,
        chunk_indices=chunk_indices,
        layout=layout,
        scale=q.shape[-1] ** -0.5,
        chunk_size=KDA_FUSED_CHUNK_SIZE,
        safe_gate=True,
        lower_bound=lower_bound,
        use_gate_in_kernel=True,
        state_v_first=False,
        epsilon=1e-6,
        use_qk_l2norm_in_kernel=True,
        use_beta_sigmoid_in_kernel=True,
        allow_neg_eigval=False,
        use_exp2=True,
        output_final_state=True,
        disable_recompute=False,
        return_intermediate_states=False,
        q_hat_out=None,
        k_hat_out=None,
        q_rstd_out=None,
        k_rstd_out=None,
        beta_eff_out=None,
        stream=stream(),
    )
    return output, final_state
