# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tilelang.ascend.language as T

from .common import normalize, normalize_impl
from .projection import HC_MULT, HIDDEN_SIZE, PROJECTION_COLS, PROJECTION_ROWS, REDUCTION_SIZE


@T.macro
def _emit_row(job, first, valid, k_grid, new_residual, x2, pre, h_in, gamma, rms_norm_eps):
    if job < valid:
        row = first + job
        if job + 1 < valid:
            T.copy(new_residual[row + 1, :, :], x2[(job + 1) % 2, :, :])
        with T.SimdVF():
            pre_regs = T.simd.alloc_local((HC_MULT,), "float32")
            for n in T.Unroll(HC_MULT):
                pre_regs[n] = T.simd.vld(pre[job, n], dist="BRC_B32")
            acc_lanes = 2 if k_grid == 1 else 1
            square_acc = T.simd.alloc_local((acc_lanes,), "float32")
            for d_offset in T.Unroll(acc_lanes):
                square_acc[d_offset] = T.simd.vdup(T.float32(0), "float32")
            for d in T.Serial(HIDDEN_SIZE // (64 * acc_lanes)):
                for d_offset in T.Unroll(acc_lanes):
                    offset = (d * acc_lanes + d_offset) * 64
                    value = T.simd.alloc_local((1,), "float32")
                    value[0] = T.simd.vmul(
                        T.simd.vcvt(T.simd.vld(x2[job % 2, 0, offset], dist="UNPK_B16"), "float32"),
                        pre_regs[0],
                    )
                    for n in T.Unroll(1, HC_MULT):
                        T.simd.vmula(
                            value[0],
                            T.simd.vcvt(T.simd.vld(x2[job % 2, n, offset], dist="UNPK_B16"), "float32"),
                            pre_regs[n],
                        )
                    rounded = T.simd.vcvt(value[0], "bfloat16")
                    rounded_fp32 = T.simd.vcvt(rounded, "float32")
                    T.simd.vsts(h_in[job, offset], rounded, dist="PK_B32", extent=64)
                    T.simd.vmula(square_acc[d_offset], rounded_fp32, rounded_fp32)
            square_sum = T.simd.vadd(square_acc[0], square_acc[1]) if acc_lanes == 2 else square_acc[0]
            total = T.simd.vdupv(T.simd.vcadd(square_sum))
            inverse = T.simd.vdiv(
                T.simd.vdup(T.float32(1), "float32"),
                T.simd.vsqrt(
                    T.simd.vadds(T.simd.vmuls(total, T.float32(1 / HIDDEN_SIZE)), rms_norm_eps),
                    precision="ftz_true",
                ),
                precision="ftz_true",
            )
            T.simd.mem_bar("VST_VLD")
            for d in T.Serial(HIDDEN_SIZE // 64):
                value = T.simd.vmul(
                    T.simd.vcvt(T.simd.vld(h_in[job, d * 64], dist="UNPK_B16"), "float32"),
                    inverse,
                )
                value = T.simd.vmul(value, T.simd.vld(gamma[d * 64]))
                T.simd.vsts(h_in[job, d * 64], T.simd.vcvt(value, "bfloat16"), dist="PK_B32", extent=64)
            T.simd.mem_bar("VST_VLD")


def split_epilogue(k_grid: int, m_tile: int, sinkhorn_iters: int):
    if k_grid != 16:
        raise ValueError("The small projection produces 16 K slices")
    M_TILE = m_tile
    rows = T.dynamic("rows")
    mm_k_grid = k_grid

    @T.prim_func
    def main(
        new_residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        partial_mm: T.Tensor((mm_k_grid, T.ceildiv(rows, M_TILE) * M_TILE, PROJECTION_COLS), "float32"),
        partial_rms: T.Tensor((k_grid * 2, rows), "float32"),
        mix_scales: T.Tensor((3,), "float32"),
        mix_bases: T.Tensor((PROJECTION_ROWS,), "float32"),
        norm_weight: T.Tensor((HIDDEN_SIZE,), "float32"),
        new_post_mix: T.Tensor((rows, HC_MULT), "float32"),
        new_comb_res_mix: T.Tensor((rows, HC_MULT, HC_MULT), "float32"),
        y: T.Tensor((rows, HIDDEN_SIZE), "bfloat16"),
        rms_norm_eps: T.float32,
        hc_norm_eps: T.float32,
        hc_pre_eps: T.float32,
        hc_post_scale: T.float32,
        sinkhorn_eps: T.float32,
    ):
        with T.Kernel(2 * rows) as block:
            token = block // 2
            parts = T.alloc_shared((mm_k_grid, PROJECTION_COLS), "float32")
            mixes = T.alloc_shared((PROJECTION_ROWS,), "float32")
            rms_parts = T.alloc_shared((k_grid * 2,), "float32")
            inverse = T.alloc_shared((1,), "float32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            pre = T.alloc_shared((1, HC_MULT), "float32")
            x2 = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            h_in = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            shift_indices = T.alloc_shared((2, 64), "uint32")
            comb = T.alloc_shared((HC_MULT, 64), "float32")
            T.copy(mix_scales, scales)
            T.copy(mix_bases, bases)
            T.copy(partial_mm[:, token, :], parts)
            T.copy(partial_rms[:, token], rms_parts)
            with T.SimtVF(threads=128):
                for q in T.Parallel(PROJECTION_ROWS):
                    # Each lane publishes once. Do not accumulate in shared memory
                    # inside a divergent branch. This kernel has exactly 16 K slices.
                    mixes[q] = (
                        parts[0, q]
                        + parts[1, q]
                        + parts[2, q]
                        + parts[3, q]
                        + parts[4, q]
                        + parts[5, q]
                        + parts[6, q]
                        + parts[7, q]
                        + parts[8, q]
                        + parts[9, q]
                        + parts[10, q]
                        + parts[11, q]
                        + parts[12, q]
                        + parts[13, q]
                        + parts[14, q]
                        + parts[15, q]
                    )
                if T.get_thread_binding() == 0:
                    inverse[0] = T.rsqrt(
                        (
                            rms_parts[0]
                            + rms_parts[1]
                            + rms_parts[2]
                            + rms_parts[3]
                            + rms_parts[4]
                            + rms_parts[5]
                            + rms_parts[6]
                            + rms_parts[7]
                            + rms_parts[8]
                            + rms_parts[9]
                            + rms_parts[10]
                            + rms_parts[11]
                            + rms_parts[12]
                            + rms_parts[13]
                            + rms_parts[14]
                            + rms_parts[15]
                            + rms_parts[16]
                            + rms_parts[17]
                            + rms_parts[18]
                            + rms_parts[19]
                            + rms_parts[20]
                            + rms_parts[21]
                            + rms_parts[22]
                            + rms_parts[23]
                            + rms_parts[24]
                            + rms_parts[25]
                            + rms_parts[26]
                            + rms_parts[27]
                            + rms_parts[28]
                            + rms_parts[29]
                            + rms_parts[30]
                            + rms_parts[31]
                        )
                        / REDUCTION_SIZE
                        + hc_norm_eps
                    )
                T.sync_threads()
            if block % 2 == 0:
                T.copy(new_residual[token, :, :], x2[0, :, :])
                T.copy(norm_weight, gamma)
                with T.SimtVF(threads=128):
                    for n in T.Parallel(HC_MULT):
                        pre[0, n] = 1.0 / (1.0 + T.exp(-(mixes[n] * inverse[0] * scales[0] + bases[n]))) + hc_pre_eps
                        new_post_mix[token, n] = hc_post_scale / (
                            1.0 + T.exp(-(mixes[n + HC_MULT] * inverse[0] * scales[1] + bases[n + HC_MULT]))
                        )
                    T.sync_threads()
                _emit_row(0, token, 1, k_grid, new_residual, x2, pre, h_in, gamma, rms_norm_eps)
                T.copy(h_in[0, :], y[token, :])
            else:
                with T.SimtVF(threads=128):
                    for lane in T.Parallel(64):
                        shift_indices[0, lane] = lane // 2 * 2 + (lane + 1) % 2
                        shift_indices[1, lane] = lane // 4 * 4 + (lane + 2) % 4
                    for i, j in T.Parallel(HC_MULT, HC_MULT):
                        q = 2 * HC_MULT + i * HC_MULT + j
                        comb[i, j] = mixes[q] * inverse[0] * scales[2] + bases[q]
                    T.sync_threads()
                if sinkhorn_iters > 0:
                    with T.SimdVF():
                        pair_index = T.simd.vld(shift_indices[0, 0])
                        quad_index = T.simd.vld(shift_indices[1, 0])
                        sink_rows = T.simd.alloc_local((HC_MULT,), "float32")
                        for i in T.Unroll(HC_MULT):
                            row = T.simd.vld(comb[i, 0])
                            pair_max = T.simd.vmax(row, T.simd.vselr(row, pair_index))
                            row_max = T.simd.vmax(pair_max, T.simd.vselr(pair_max, quad_index))
                            row = T.simd.vsub(row, row_max)
                            row = T.simd.vexp(row, precision="ftz_true")
                            pair_sum = T.simd.vadd(row, T.simd.vselr(row, pair_index))
                            row_sum = T.simd.vadd(pair_sum, T.simd.vselr(pair_sum, quad_index))
                            row = T.simd.vdiv(row, row_sum, precision="ftz_true")
                            sink_rows[i] = T.simd.vadds(row, sinkhorn_eps)
                        for iteration in T.Serial(sinkhorn_iters):
                            col_sum = T.simd.vadd(
                                T.simd.vadd(sink_rows[0], sink_rows[1]),
                                T.simd.vadd(sink_rows[2], sink_rows[3]),
                            )
                            col_denom = T.simd.vadds(col_sum, sinkhorn_eps)
                            for i in T.Unroll(HC_MULT):
                                sink_rows[i] = T.simd.vdiv(sink_rows[i], col_denom, precision="ftz_true")
                            if iteration + 1 < sinkhorn_iters:
                                for i in T.Unroll(HC_MULT):
                                    row = sink_rows[i]
                                    pair_sum = T.simd.vadd(row, T.simd.vselr(row, pair_index))
                                    row_sum = T.simd.vadd(pair_sum, T.simd.vselr(pair_sum, quad_index))
                                    row_denom = T.simd.vadds(row_sum, sinkhorn_eps)
                                    sink_rows[i] = T.simd.vdiv(row, row_denom, precision="ftz_true")
                        for i in T.Unroll(HC_MULT):
                            T.simd.vsts(comb[i, 0], sink_rows[i])
                        T.simd.mem_bar("VST_VLD")
                T.copy(comb[:, :HC_MULT], new_comb_res_mix[token, :, :])

    return main


def parallel_program(k_grid: int, m_tile: int, sinkhorn_iters: int):
    """Compute activations and Sinkhorn independently from the same projection partials."""
    if k_grid != 4 or sinkhorn_iters != 20:
        raise ValueError("Parallel megaMHC requires four K partitions and 20 Sinkhorn iterations")
    M_TILE = m_tile
    rows = T.dynamic("rows")

    @T.prim_func
    def main(
        new_residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        partial_mm: T.Tensor((k_grid, T.ceildiv(rows, M_TILE) * M_TILE, PROJECTION_COLS), "float32"),
        partial_rms: T.Tensor((rows, k_grid * 2), "float32"),
        mix_scales: T.Tensor((3,), "float32"),
        mix_bases: T.Tensor((PROJECTION_ROWS,), "float32"),
        norm_weight: T.Tensor((HIDDEN_SIZE,), "float32"),
        new_post_mix: T.Tensor((rows, HC_MULT), "float32"),
        new_comb_res_mix: T.Tensor((rows, HC_MULT, HC_MULT), "float32"),
        y: T.Tensor((rows, HIDDEN_SIZE), "bfloat16"),
        rms_norm_eps: T.float32,
        hc_norm_eps: T.float32,
        hc_pre_eps: T.float32,
        hc_post_scale: T.float32,
        sinkhorn_eps: T.float32,
    ):
        # A vector block owns one activation row. Spare blocks process the
        # 4 x 4 matrices in groups of 16, one 4-lane group per token.
        with T.Kernel(rows + T.ceildiv(rows, 16)) as block:
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            parts = T.alloc_shared((4, 16, PROJECTION_COLS), "float32")
            rms_parts = T.alloc_shared((16, 8), "float32")
            inverses = T.alloc_shared((16,), "float32")
            pre = T.alloc_shared((1, HC_MULT), "float32")
            post = T.alloc_shared((1, HC_MULT), "float32")
            comb = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            x2 = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            h_in = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            T.copy(mix_scales, scales)
            T.copy(mix_bases, bases)
            if block < rows:
                T.copy(norm_weight, gamma)
                T.copy(new_residual[block, :, :], x2[0, :, :])
                for k in T.Unroll(4):
                    T.copy(partial_mm[k, block, :8], parts[k, 0, :8])
                T.copy(partial_rms[block, :], rms_parts[0, :])
                with T.SimtVF(threads=128):
                    for n in T.Parallel(HC_MULT):
                        a = rms_parts[0, 0] + rms_parts[0, 1] + rms_parts[0, 2] + rms_parts[0, 3]
                        b = a + rms_parts[0, 4] + rms_parts[0, 5] + rms_parts[0, 6] + rms_parts[0, 7]
                        inv = T.rsqrt(b / REDUCTION_SIZE + hc_norm_eps)
                        u = parts[0, 0, n] + parts[1, 0, n] + parts[2, 0, n] + parts[3, 0, n]
                        v = parts[0, 0, n + 4] + parts[1, 0, n + 4] + parts[2, 0, n + 4] + parts[3, 0, n + 4]
                        pre[0, n] = 1.0 / (1.0 + T.exp(-(u * inv * scales[0] + bases[n]))) + hc_pre_eps
                        post[0, n] = hc_post_scale / (1.0 + T.exp(-(v * inv * scales[1] + bases[n + 4])))
                    T.sync_threads()
                T.copy(post[0, :], new_post_mix[block, :])
                _emit_row(0, block, 1, k_grid, new_residual, x2, pre, h_in, gamma, rms_norm_eps)
                T.copy(h_in[0, :], y[block, :])
            else:
                first = (block - rows) * 16
                valid = T.min(16, rows - first)
                for k in T.Unroll(4):
                    T.copy(partial_mm[k, first : first + valid, :], parts[k, :valid, :])
                T.copy(partial_rms[first : first + valid, :], rms_parts[:valid, :])
                with T.SimtVF(threads=256):
                    for lane in T.Parallel(64):
                        shift_indices[0, lane] = lane // 2 * 2 + (lane + 1) % 2
                        shift_indices[1, lane] = lane // 4 * 4 + (lane + 2) % 4
                        shift_indices[2, lane] = lane // 4 * 4 + 3 - lane % 4
                    for r in T.Parallel(16):
                        if r < valid:
                            a = rms_parts[r, 0] + rms_parts[r, 1] + rms_parts[r, 2] + rms_parts[r, 3]
                            b = a + rms_parts[r, 4] + rms_parts[r, 5] + rms_parts[r, 6] + rms_parts[r, 7]
                            inverses[r] = T.rsqrt(b / REDUCTION_SIZE + hc_norm_eps)
                    T.sync_threads()
                    for r, i, j in T.Parallel(16, HC_MULT, HC_MULT):
                        if r < valid:
                            q = 2 * HC_MULT + i * HC_MULT + j
                            logit = parts[0, r, q] + parts[1, r, q] + parts[2, r, q] + parts[3, r, q]
                            diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
                            comb[diag, r * HC_MULT + i] = logit * inverses[r] * scales[2] + bases[q]
                    T.sync_threads()
                normalize_impl(comb, comb, shift_indices, sinkhorn_eps, sinkhorn_iters, True)
                with T.SimtVF(threads=256):
                    for r, i, j in T.Parallel(16, HC_MULT, HC_MULT):
                        if r < valid:
                            diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
                            new_comb_res_mix[first + r, i, j] = comb[diag, r * HC_MULT + j]

    return main


def epilogue_program(k_grid: int, m_tile: int, sinkhorn_iters: int, batch: int):
    M_TILE = m_tile
    rows = T.dynamic("rows")
    mm_k_grid = max(2, k_grid)

    @T.prim_func
    def main(
        new_residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        partial_mm: T.Tensor((mm_k_grid, T.ceildiv(rows, M_TILE) * M_TILE, PROJECTION_COLS), "float32"),
        partial_rms: T.Tensor((rows, k_grid * 2), "float32"),
        mix_scales: T.Tensor((3,), "float32"),
        mix_bases: T.Tensor((PROJECTION_ROWS,), "float32"),
        norm_weight: T.Tensor((HIDDEN_SIZE,), "float32"),
        new_post_mix: T.Tensor((rows, HC_MULT), "float32"),
        new_comb_res_mix: T.Tensor((rows, HC_MULT, HC_MULT), "float32"),
        y: T.Tensor((rows, HIDDEN_SIZE), "bfloat16"),
        rms_norm_eps: T.float32,
        hc_norm_eps: T.float32,
        hc_pre_eps: T.float32,
        hc_post_scale: T.float32,
        sinkhorn_eps: T.float32,
    ):
        with T.Kernel(T.ceildiv(rows, batch)) as block:
            parts = T.alloc_shared((mm_k_grid, batch, PROJECTION_COLS), "float32")
            rms_parts = T.alloc_shared((batch, k_grid * 2), "float32")
            inverses = T.alloc_shared((batch,), "float32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            pre = T.alloc_shared((batch, HC_MULT), "float32")
            post = T.alloc_shared((batch, HC_MULT), "float32")
            comb = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            x2 = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            h_in = T.alloc_shared((batch, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            # One contiguous group per core. Only the last group may be short.
            first = block * batch
            # Groups of one have no partial tail. Keeping this static lets the
            # DMA planner prove equal copy lengths for that case.
            valid = 1 if batch == 1 else T.min(batch, rows - first)
            T.copy(mix_scales, scales)
            T.copy(mix_bases, bases)
            T.copy(norm_weight, gamma)
            T.copy(new_residual[first, :, :], x2[0, :, :])
            for k in T.Unroll(mm_k_grid):
                T.copy(partial_mm[k, first : first + valid, :], parts[k, :valid, :])
            T.copy(partial_rms[first : first + valid, :], rms_parts[:valid, :])
            with T.SimtVF(threads=128):
                # Both permutations stay inside a four-lane token. Unused lanes
                # cannot affect valid tokens and are excluded from the stores.
                for lane in T.Parallel(64):
                    shift_indices[0, lane] = lane // 2 * 2 + (lane + 1) % 2
                    shift_indices[2, lane] = lane // 4 * 4 + 3 - lane % 4
                    shift_indices[1, lane] = lane // 4 * 4 + (lane + 2) % 4
                for r in T.Parallel(batch):
                    if r < valid:
                        # Accumulate in the owning lane, publish only the final inverse.
                        total_rms = rms_parts[r, 0] + rms_parts[r, 1]
                        if k_grid >= 2:
                            total_rms = total_rms + rms_parts[r, 2] + rms_parts[r, 3]
                        if k_grid == 4:
                            total_rms = (
                                total_rms + rms_parts[r, 4] + rms_parts[r, 5] + rms_parts[r, 6] + rms_parts[r, 7]
                            )
                        inverses[r] = T.rsqrt(total_rms / REDUCTION_SIZE + hc_norm_eps)
                T.sync_threads()
                for r, n in T.Parallel(batch, HC_MULT):
                    if r < valid:
                        pre_mix = parts[0, r, n] + parts[1, r, n]
                        if mm_k_grid == 4:
                            pre_mix = pre_mix + parts[2, r, n] + parts[3, r, n]
                        pre[r, n] = 1.0 / (1.0 + T.exp(-(pre_mix * inverses[r] * scales[0] + bases[n]))) + hc_pre_eps
                        post_mix = parts[0, r, n + HC_MULT] + parts[1, r, n + HC_MULT]
                        if mm_k_grid == 4:
                            post_mix = post_mix + parts[2, r, n + HC_MULT] + parts[3, r, n + HC_MULT]
                        post[r, n] = hc_post_scale / (
                            1.0 + T.exp(-(post_mix * inverses[r] * scales[1] + bases[n + HC_MULT]))
                        )
                for r, i, j in T.Parallel(batch, HC_MULT, HC_MULT):
                    if r < valid:
                        q = 2 * HC_MULT + i * HC_MULT + j
                        logit = parts[0, r, q] + parts[1, r, q]
                        if mm_k_grid == 4:
                            logit = logit + parts[2, r, q] + parts[3, r, q]
                        comb[(i + j) % 2 + ((i // 2 + j // 2) % 2) * 2, r * HC_MULT + i] = (
                            logit * inverses[r] * scales[2] + bases[q]
                        )
                T.sync_threads()
            T.copy(post[:valid, :], new_post_mix[first : first + valid, :])
            for j in T.Unroll(batch):
                _emit_row(j, first, valid, k_grid, new_residual, x2, pre, h_in, gamma, rms_norm_eps)
            T.copy(h_in[:valid, :], y[first : first + valid, :])

            normalize(comb, comb, shift_indices, sinkhorn_eps, sinkhorn_iters)
            with T.SimtVF(threads=128):
                for r, i, j in T.Parallel(batch, HC_MULT, HC_MULT):
                    if r < valid:
                        diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
                        idx = j if sinkhorn_iters > 0 else i
                        new_comb_res_mix[first + r, i, j] = comb[diag, r * HC_MULT + idx]

    return main
