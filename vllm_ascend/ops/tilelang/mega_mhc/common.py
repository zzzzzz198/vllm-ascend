# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tilelang.ascend.language as T

from .projection import HC_MULT, HIDDEN_SIZE, REDUCTION_SIZE


@T.macro
def normalize_impl(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters, share_inverse):
    # The original binary tree adds lanes (0,1) and (2,3) before merging.
    # XOR swaps sibling terms or swaps those pairs without regrouping the sums.
    # d = row xor column. A lane in register d holds one matrix element.
    # Permuting lanes by d switches the axis, preserving every four-lane group.
    if sinkhorn_iters > 0:
        with T.SimdVF():
            rotations = T.simd.alloc_local((3,), "uint32")
            for d in T.Unroll(3):
                rotations[d] = T.simd.vld(shift_indices[d, 0])
            values = T.simd.alloc_local((HC_MULT,), "float32")
            for d in T.Unroll(HC_MULT):
                values[d] = T.simd.vld(sink_values[d, 0])
            maximum = T.simd.vmax(T.simd.vmax(values[0], values[1]), T.simd.vmax(values[2], values[3]))
            for d in T.Unroll(HC_MULT):
                values[d] = T.simd.vexp(T.simd.vsub(values[d], maximum), precision="ftz_true")
            total = T.simd.vadd(T.simd.vadd(values[0], values[1]), T.simd.vadd(values[2], values[3]))
            for d in T.Unroll(HC_MULT):
                values[d] = T.simd.vadds(T.simd.vdiv(values[d], total, precision="ftz_true"), sinkhorn_eps)
            # Column, row, ..., column. The last pass leaves column lanes.
            for it in T.Serial(2 * sinkhorn_iters - 1):
                for d in T.Unroll(1, HC_MULT):
                    values[d] = T.simd.vselr(values[d], rotations[d - 1])
                axis_sum = T.simd.vadd(T.simd.vadd(values[0], values[1]), T.simd.vadd(values[2], values[3]))
                denom = T.simd.vadds(axis_sum, sinkhorn_eps)
                if share_inverse:
                    # Four diagonal registers use the same per-lane denominator.
                    inv = T.simd.vdiv(T.simd.vdup(T.float32(1), "float32"), denom, precision="ftz_true")
                    for d in T.Unroll(HC_MULT):
                        values[d] = T.simd.vmul(values[d], inv)
                else:
                    for d in T.Unroll(HC_MULT):
                        values[d] = T.simd.vdiv(values[d], denom, precision="ftz_true")
            for d in T.Unroll(HC_MULT):
                T.simd.vsts(sink_output[d, 0], values[d])
            T.simd.mem_bar("VST_VLD")


@T.macro
def normalize(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters):
    normalize_impl(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters, False)


@T.macro
def preload_post_row(x_tile, residual_tile, dst, post, comb, rms_history, wave, local_row):
    with T.SimdVF():
        fp32_mask = T.simd.pset(32, "PAT_ALL")
        bf16_mask = T.simd.pset(16, "PAT_ALL")
        square_acc = T.simd.alloc_local((HC_MULT,), "float32")
        for output_head in T.Unroll(HC_MULT):
            square_acc[output_head] = T.simd.vdup(T.float32(0), "float32")
        post_regs = T.simd.alloc_local((HC_MULT,), "float32")
        comb_regs = T.simd.alloc_local((HC_MULT * HC_MULT,), "float32")
        for output_head in T.Unroll(HC_MULT):
            post_regs[output_head] = T.simd.vld(post[local_row, output_head], dist="BRC_B32")
        for input_head in T.Unroll(HC_MULT):
            for output_head in T.Unroll(HC_MULT):
                comb_regs[input_head * HC_MULT + output_head] = T.simd.vld(
                    comb[local_row, input_head, output_head], dist="BRC_B32"
                )
        # Interleave neighboring vectors while retaining the RMS sum order.
        for vpair in T.Serial(HIDDEN_SIZE // 128):
            for part in T.Unroll(2):
                vector = vpair * 2 + part
                values = T.simd.alloc_local((HC_MULT,), "float32")
                x_value = T.simd.vcvt(
                    T.simd.vld(x_tile[0, vector * 64], dist="UNPK_B16"),
                    "float32",
                    mask=bf16_mask,
                )
                for output_head in T.Unroll(HC_MULT):
                    values[output_head] = T.simd.vmul(x_value, post_regs[output_head], mask=fp32_mask)
                sources = T.simd.alloc_local((HC_MULT,), "float32")
                for input_head in T.Unroll(HC_MULT):
                    sources[input_head] = T.simd.vcvt(
                        T.simd.vld(residual_tile[0, input_head, vector * 64], dist="UNPK_B16"),
                        "float32",
                        mask=bf16_mask,
                    )
                for input_head in T.Unroll(HC_MULT):
                    for output_head in T.Unroll(HC_MULT):
                        T.simd.vmula(
                            values[output_head],
                            sources[input_head],
                            comb_regs[input_head * HC_MULT + output_head],
                            mask=fp32_mask,
                        )
                # Issue all FP32 square accumulations before BF16 conversion and writeback.
                for output_head in T.Unroll(HC_MULT):
                    T.simd.vmula(square_acc[output_head], values[output_head], values[output_head], mask=fp32_mask)
                for output_head in T.Unroll(HC_MULT):
                    rounded = T.simd.vcvt(values[output_head], "bfloat16", mask=bf16_mask)
                    T.simd.vsts(
                        dst[0, output_head, vector * 64],
                        rounded,
                        dist="PK_B32",
                        extent=64,
                    )
        scalar_mask = T.simd.pset(32, "PAT_VL1")
        total = T.simd.vdupv(
            T.simd.vcadd(
                T.simd.vadd(
                    T.simd.vadd(square_acc[0], square_acc[1]),
                    T.simd.vadd(square_acc[2], square_acc[3]),
                )
            )
        )
        T.simd.vsts(rms_history[wave % 3, local_row], total, scalar_mask, dist="ONEPT_B32", extent=1)


@T.macro
def buffered_even(x2, h_in, gamma, pre, rms_norm_eps, local_row, even_state, work0, work1):
    with T.SimdVF():
        pre_regs = T.simd.alloc_local((HC_MULT,), "float32")
        for n in T.Unroll(HC_MULT):
            pre_regs[n] = T.simd.vld(pre[local_row, n], dist="BRC_B32")
        square_acc = T.simd.alloc_local((2,), "float32")
        for d_offset in T.Unroll(2):
            square_acc[d_offset] = T.simd.vdup(T.float32(0), "float32")
        for d in T.Serial(HIDDEN_SIZE // 256):
            for d_offset in T.Unroll(2):
                offset = (d * 2 + d_offset) * 64 + 0 * (HIDDEN_SIZE // 2)
                value = T.simd.alloc_local((1,), "float32")
                value[0] = T.simd.vmul(
                    T.simd.vcvt(T.simd.vld(x2[0, 0, offset], dist="UNPK_B16"), "float32"),
                    pre_regs[0],
                )
                for n in T.Unroll(1, HC_MULT):
                    T.simd.vmula(
                        value[0],
                        T.simd.vcvt(
                            T.simd.vld(x2[0, n, offset], dist="UNPK_B16"),
                            "float32",
                        ),
                        pre_regs[n],
                    )
                rounded = T.simd.vcvt(value[0], "bfloat16")
                rounded_fp32 = T.simd.vcvt(rounded, "float32")
                # Preserve the BF16 rounding used in the row sum and normalization.
                T.simd.vsts(work0[(d * 2 + d_offset) * 64], rounded_fp32)
                T.simd.vmula(square_acc[d_offset], rounded_fp32, rounded_fp32)
        for d in T.Serial(HIDDEN_SIZE // 256):
            for d_offset in T.Unroll(2):
                offset = (d * 2 + d_offset) * 64 + 1 * (HIDDEN_SIZE // 2)
                value = T.simd.alloc_local((1,), "float32")
                value[0] = T.simd.vmul(
                    T.simd.vcvt(T.simd.vld(x2[0, 0, offset], dist="UNPK_B16"), "float32"),
                    pre_regs[0],
                )
                for n in T.Unroll(1, HC_MULT):
                    T.simd.vmula(
                        value[0],
                        T.simd.vcvt(
                            T.simd.vld(x2[0, n, offset], dist="UNPK_B16"),
                            "float32",
                        ),
                        pre_regs[n],
                    )
                rounded = T.simd.vcvt(value[0], "bfloat16")
                rounded_fp32 = T.simd.vcvt(rounded, "float32")
                T.simd.vsts(work1[(d * 2 + d_offset) * 64], rounded_fp32)
                T.simd.vmula(square_acc[d_offset], rounded_fp32, rounded_fp32)
        total = T.simd.vdupv(T.simd.vcadd(T.simd.vadd(square_acc[0], square_acc[1])))
        inverse = T.simd.vdiv(
            T.simd.vdup(T.float32(1), "float32"),
            T.simd.vsqrt(
                T.simd.vadds(T.simd.vmuls(total, T.float32(1 / HIDDEN_SIZE)), rms_norm_eps),
                precision="ftz_true",
            ),
            precision="ftz_true",
        )
        mask = T.simd.pset(32, "PAT_VL1")
        T.simd.vsts(even_state[0], inverse, mask, dist="ONEPT_B32", extent=1)
        T.simd.mem_bar("VST_VLD")


@T.macro
def buffered_odd(x2, h_in, gamma, pre, rms_norm_eps, local_row, even_state, work0, work1):
    with T.SimdVF():
        pre_regs = T.simd.alloc_local((HC_MULT,), "float32")
        for n in T.Unroll(HC_MULT):
            pre_regs[n] = T.simd.vld(pre[local_row, n], dist="BRC_B32")
        square_acc = T.simd.alloc_local((2,), "float32")
        for d_offset in T.Unroll(2):
            square_acc[d_offset] = T.simd.vdup(T.float32(0), "float32")
        for d in T.Serial(HIDDEN_SIZE // 128):
            for d_offset in T.Unroll(2):
                offset = (d * 2 + d_offset) * 64
                value = T.simd.alloc_local((1,), "float32")
                value[0] = T.simd.vmul(
                    T.simd.vcvt(T.simd.vld(x2[0, 0, offset], dist="UNPK_B16"), "float32"),
                    pre_regs[0],
                )
                for n in T.Unroll(1, HC_MULT):
                    T.simd.vmula(
                        value[0],
                        T.simd.vcvt(
                            T.simd.vld(x2[0, n, offset], dist="UNPK_B16"),
                            "float32",
                        ),
                        pre_regs[n],
                    )
                rounded = T.simd.vcvt(value[0], "bfloat16")
                rounded_fp32 = T.simd.vcvt(rounded, "float32")
                T.simd.vsts(h_in[1, offset], rounded, dist="PK_B32", extent=64)
                T.simd.vmula(square_acc[d_offset], rounded_fp32, rounded_fp32)
        total = T.simd.vdupv(T.simd.vcadd(T.simd.vadd(square_acc[0], square_acc[1])))
        inverse = T.simd.vdiv(
            T.simd.vdup(T.float32(1), "float32"),
            T.simd.vsqrt(
                T.simd.vadds(T.simd.vmuls(total, T.float32(1 / HIDDEN_SIZE)), rms_norm_eps),
                precision="ftz_true",
            ),
            precision="ftz_true",
        )
        even_inv = T.simd.vld(even_state[0], dist="BRC_B32")
        T.simd.mem_bar("VST_VLD")
        for d in T.Serial(HIDDEN_SIZE // 128):
            weight = T.simd.vld(gamma[d * 64 + 0 * (HIDDEN_SIZE // 2)])
            even = T.simd.vld(work0[d * 64])
            odd = T.simd.vcvt(T.simd.vld(h_in[1, d * 64 + 0 * (HIDDEN_SIZE // 2)], dist="UNPK_B16"), "float32")
            even_value = T.simd.vmul(T.simd.vmul(even, even_inv), weight)
            odd_value = T.simd.vmul(T.simd.vmul(odd, inverse), weight)
            T.simd.vsts(
                h_in[0, d * 64 + 0 * (HIDDEN_SIZE // 2)], T.simd.vcvt(even_value, "bfloat16"), dist="PK_B32", extent=64
            )
            T.simd.vsts(
                h_in[1, d * 64 + 0 * (HIDDEN_SIZE // 2)], T.simd.vcvt(odd_value, "bfloat16"), dist="PK_B32", extent=64
            )
        for d in T.Serial(HIDDEN_SIZE // 128):
            weight = T.simd.vld(gamma[d * 64 + 1 * (HIDDEN_SIZE // 2)])
            even = T.simd.vld(work1[d * 64])
            odd = T.simd.vcvt(T.simd.vld(h_in[1, d * 64 + 1 * (HIDDEN_SIZE // 2)], dist="UNPK_B16"), "float32")
            even_value = T.simd.vmul(T.simd.vmul(even, even_inv), weight)
            odd_value = T.simd.vmul(T.simd.vmul(odd, inverse), weight)
            T.simd.vsts(
                h_in[0, d * 64 + 1 * (HIDDEN_SIZE // 2)], T.simd.vcvt(even_value, "bfloat16"), dist="PK_B32", extent=64
            )
            T.simd.vsts(
                h_in[1, d * 64 + 1 * (HIDDEN_SIZE // 2)], T.simd.vcvt(odd_value, "bfloat16"), dist="PK_B32", extent=64
            )
        T.simd.mem_bar("VST_VLD")


WAVE_ROWS = 512

BLOCK_ROWS = 16

AIV_ROWS = 8

K_TILE = 256

GEMM_K = HC_MULT * K_TILE

CUBE_FLAG_BASE = 8


@T.macro
def flush(aiv_rows, first, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters):
    normalize(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)
    # One thread per matrix element in this subcore. No partial second pass.
    with T.SimtVF(threads=aiv_rows * HC_MULT * HC_MULT):
        for local_row, i, j in T.Parallel(aiv_rows, HC_MULT, HC_MULT):
            diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
            if sinkhorn_iters > 0:
                new_comb_res_mix[first + local_row, i, j] = sink_output[diag, local_row * HC_MULT + j]
            else:
                new_comb_res_mix[first + local_row, i, j] = sink_values[diag, local_row * HC_MULT + i]


CORES = WAVE_ROWS // BLOCK_ROWS

BAND = 8

PITCH = BAND * BLOCK_ROWS


@T.macro
def emit_sinkhorn_flush(
    first_row,
    new_comb_res_mix,
    sink_values,
    sink_output,
    shift_indices,
    sinkhorn_eps,
    sinkhorn_iters,
    waves,
):
    normalize(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)
    with T.SimtVF(threads=128):
        for local_row, i, j in T.Parallel(AIV_ROWS, HC_MULT, HC_MULT):
            diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
            if sinkhorn_iters > 0:
                new_comb_res_mix[first_row + local_row, i, j] = sink_output[diag, local_row * HC_MULT + j]
                if waves > 1:
                    new_comb_res_mix[first_row + PITCH + local_row, i, j] = sink_output[
                        diag, (AIV_ROWS + local_row) * HC_MULT + j
                    ]
            else:
                new_comb_res_mix[first_row + local_row, i, j] = sink_values[diag, local_row * HC_MULT + i]
                if waves > 1:
                    new_comb_res_mix[first_row + PITCH + local_row, i, j] = sink_values[
                        diag, (AIV_ROWS + local_row) * HC_MULT + i
                    ]


@T.macro
def coefficients(
    aiv_rows,
    first_row,
    offset,
    wave,
    parts,
    pre,
    scales,
    bases,
    rms_history,
    sink_values,
    new_post_mix,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
):
    # The first half of the group computes pre, the other half computes post.
    # Each lane also supplies two entries for the diagonal Sinkhorn layout.
    # Both mix values are ready before any lane writes its results.
    # The contiguous upper plane is copied out as a single post row group.
    with T.SimtVF(threads=aiv_rows * 2 * HC_MULT):
        for half, local_row, j in T.Parallel(2, aiv_rows, HC_MULT):
            inv = T.rsqrt(rms_history[wave % 3, local_row] / REDUCTION_SIZE + hc_norm_eps)
            col = half * HC_MULT + j
            value = parts[2 * wave, local_row, col] + parts[2 * wave + 1, local_row, col]
            i0 = half * 2
            q0 = 2 * HC_MULT + i0 * HC_MULT + j
            q1 = q0 + HC_MULT
            c0 = parts[2 * wave, local_row, q0] + parts[2 * wave + 1, local_row, q0]
            c1 = parts[2 * wave, local_row, q1] + parts[2 * wave + 1, local_row, q1]
            v0 = c0 * inv * scales[2] + bases[q0]
            v1 = c1 * inv * scales[2] + bases[q1]
            num = T.if_then_else(half == 0, T.float32(1.0), hc_post_scale)
            eps = T.if_then_else(half == 0, hc_pre_eps, T.float32(0.0))
            pre[half * aiv_rows + local_row, j] = num / (1.0 + T.exp(-(value * inv * scales[half] + bases[col]))) + eps
            diag = ((half + j // 2) % 2) * 2
            sink_values[diag + j % 2, (offset + local_row) * HC_MULT + i0] = v0
            sink_values[diag + (j + 1) % 2, (offset + local_row) * HC_MULT + i0 + 1] = v1
        T.sync_threads()
    T.copy(pre[aiv_rows:, :], new_post_mix[first_row : first_row + aiv_rows, :])


STEP = 4  # Two vector subcores, each processing a pair of rows.


@T.macro
def emit_cube_ready(row, flag_id, accum, sync_scratch):
    T.ascend_cross_core_set_flag(2, "PIPE_FIX", flag_id)


@T.macro
def emit_wait_cube(row, flag_id, post, sync_scratch):
    T.ascend_cross_core_wait_flag(2, "PIPE_MTE3", flag_id)
