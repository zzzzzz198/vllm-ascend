# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tilelang.ascend.language as T

from .common import CORES, GEMM_K, WAVE_ROWS, normalize
from .projection import HC_MULT, HIDDEN_SIZE, PROJECTION_COLS, PROJECTION_ROWS, REDUCTION_SIZE

TILE = GEMM_K // HC_MULT

HALF = HIDDEN_SIZE // TILE // 2

STEP = 4

PERSIST = 3

OFFSET = HALF * 2 - PERSIST


@T.macro
def project(row_start, live, new_residual, fn, wave, parts, a_l1, b_l1, accum, pinned):
    for k in T.Pipelined(2 * HALF, num_stages=3, annotations={"enable_offset": True}):
        with T.Stage(0):
            if k < OFFSET:
                for head in T.Unroll(HC_MULT):
                    T.copy(
                        fn[:PROJECTION_ROWS, head * HIDDEN_SIZE + k * TILE : head * HIDDEN_SIZE + (k + 1) * TILE],
                        b_l1[:PROJECTION_ROWS, head * TILE : (head + 1) * TILE],
                    )
        with T.Stage(1):
            for head in T.Unroll(HC_MULT):
                T.copy(
                    new_residual[wave, row_start : row_start + live, head, k * TILE : (k + 1) * TILE],
                    a_l1[:live, head * TILE : (head + 1) * TILE],
                    l2_cache_ctrl="NORMAL_LV",
                )
        with T.Stage(2):
            if k >= OFFSET:
                T.gemm(
                    a_l1[:, :],
                    pinned[k - OFFSET, :, :],
                    accum[k // HALF, :, :],
                    transpose_B=True,
                    clear_accum=(k % HALF == 0),
                )
            else:
                T.gemm(
                    a_l1[:, :],
                    b_l1[:, :],
                    accum[k // HALF, :, :],
                    transpose_B=True,
                    clear_accum=(k % HALF == 0),
                )
    # Transfer the live rows in two equal halves. Both physical
    # accumulators use a 32-row pitch, even on the shorter cores.
    for part in T.Unroll(2):
        T.dual_copy(
            accum[part, : live // 2 * 2, :PROJECTION_COLS], parts[wave * 2 + part, : live // 2, :PROJECTION_COLS]
        )


@T.macro
def flush(count, first, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters):
    normalize(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)
    with T.SimtVF(threads=128):
        for local_row, i, j in T.Parallel(16, HC_MULT, HC_MULT):
            if local_row < count:
                diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
                if sinkhorn_iters > 0:
                    new_comb_res_mix[first + local_row, i, j] = sink_output[diag, local_row * HC_MULT + j]
                else:
                    new_comb_res_mix[first + local_row, i, j] = sink_values[diag, local_row * HC_MULT + i]


@T.macro
def compute_post_row(x_tile, residual_tile, post, comb, rms_history, wave, local_row):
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
                for input_head in T.Unroll(HC_MULT):
                    source = T.simd.vcvt(
                        T.simd.vld(residual_tile[wave % 2, input_head, vector * 64], dist="UNPK_B16"),
                        "float32",
                        mask=bf16_mask,
                    )
                    for output_head in T.Unroll(HC_MULT):
                        T.simd.vmula(
                            values[output_head],
                            source,
                            comb_regs[input_head * HC_MULT + output_head],
                            mask=fp32_mask,
                        )
                for output_head in T.Unroll(HC_MULT):
                    rounded = T.simd.vcvt(values[output_head], "bfloat16", mask=bf16_mask)
                    T.simd.vmula(square_acc[output_head], values[output_head], values[output_head], mask=fp32_mask)
                    T.simd.vsts(
                        residual_tile[wave % 2, output_head, vector * 64],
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
def emit_post_wave(
    first_row,
    count,
    wave,
    x,
    residual,
    post_mix,
    comb_res_mix,
    new_residual,
    x_tile,
    residual_tile,
    x_odd,
    residual_odd,
    post,
    comb,
    rms_history,
):
    T.copy(x[first_row, :], x_tile[0, :])
    T.copy(residual[first_row, :, :], residual_tile[wave % 2, :, :])
    T.copy(post_mix[first_row : first_row + count, :], post[:count, :])
    T.copy(comb_res_mix[first_row : first_row + count, :, :], comb[:count, :, :])
    # Keep the slots distinct so the next DMA has no dependency on
    # the current vector computation. Only the final even prefetch is masked.
    for pair in T.Serial(count // 2):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(x[row + 1, :], x_odd[0, :])
        T.copy(residual[row + 1, :, :], residual_odd[wave % 2, :, :])
        compute_post_row(x_tile, residual_tile, post, comb, rms_history, wave, local_row)
        T.copy(
            residual_tile[wave % 2, :, :],
            new_residual[wave, row - wave * new_residual.shape[1], :, :],
            l2_cache_ctrl="NORMAL_LV",
        )
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < count // 2:
            T.copy(x[row + 1, :], x_tile[0, :])
            T.copy(residual[row + 1, :, :], residual_tile[wave % 2, :, :])
        compute_post_row(x_odd, residual_odd, post, comb, rms_history, wave, local_row)
        T.copy(
            residual_odd[wave % 2, :, :],
            new_residual[wave, row - wave * new_residual.shape[1], :, :],
            l2_cache_ctrl="NORMAL_LV",
        )


@T.macro
def compute_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, local_row, wave):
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
                    T.simd.vcvt(T.simd.vld(x2[wave % 2, 0, offset], dist="UNPK_B16"), "float32"),
                    pre_regs[0],
                )
                for n in T.Unroll(1, HC_MULT):
                    T.simd.vmula(
                        value[0],
                        T.simd.vcvt(
                            T.simd.vld(x2[wave % 2, n, offset], dist="UNPK_B16"),
                            "float32",
                        ),
                        pre_regs[n],
                    )
                rounded = T.simd.vcvt(value[0], "bfloat16")
                rounded_fp32 = T.simd.vcvt(rounded, "float32")
                T.simd.vsts(h_in[local_row % 2, offset], rounded, dist="PK_B32", extent=64)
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
        T.simd.mem_bar("VST_VLD")
        for d in T.Serial(HIDDEN_SIZE // 64):
            value = T.simd.vmul(
                T.simd.vcvt(T.simd.vld(h_in[local_row % 2, d * 64], dist="UNPK_B16"), "float32"),
                inverse,
            )
            value = T.simd.vmul(value, T.simd.vld(gamma[d * 64]))
            T.simd.vsts(
                h_in[local_row % 2, d * 64],
                T.simd.vcvt(value, "bfloat16"),
                dist="PK_B32",
                extent=64,
            )
        T.simd.mem_bar("VST_VLD")


@T.macro
def emit_epilogue_wave(
    first_row,
    count,
    wave,
    new_residual,
    new_post_mix,
    new_comb_res_mix,
    y,
    rms_norm_eps,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    x2,
    residual_odd,
    h_in,
    gamma,
    parts,
    pre,
    scales,
    bases,
    rms_history,
    sink_values,
):
    with T.SimtVF(threads=128):
        for local_row, i, j in T.Parallel(16, HC_MULT, HC_MULT):
            if local_row < count:
                inv = T.rsqrt(rms_history[wave % 3, local_row] / REDUCTION_SIZE + hc_norm_eps)
                index = 2 * HC_MULT + i * HC_MULT + j
                coeff = parts[2 * wave, local_row, index] + parts[2 * wave + 1, local_row, index]
                sink_values[(i + j) % 2 + ((i // 2 + j // 2) % 2) * 2, local_row * HC_MULT + i] = (
                    coeff * inv * scales[2] + bases[index]
                )
                if i == 0:
                    coef0 = parts[2 * wave, local_row, j] + parts[2 * wave + 1, local_row, j]
                    coef1 = parts[2 * wave, local_row, j + HC_MULT] + parts[2 * wave + 1, local_row, j + HC_MULT]
                    pre[local_row, j] = 1.0 / (1.0 + T.exp(-(coef0 * inv * scales[0] + bases[j]))) + hc_pre_eps
                    new_post_mix[first_row + local_row, j] = hc_post_scale / (
                        1.0 + T.exp(-(coef1 * inv * scales[1] + bases[j + HC_MULT]))
                    )
        T.sync_threads()
    # Finish the last two Post rows directly from the two live slots.
    # Refilling the even slot overlaps processing the last odd row.
    compute_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, count - 2, wave)
    T.copy(new_residual[wave, first_row - wave * new_residual.shape[1], :, :], x2[wave % 2, :, :])
    compute_epilogue_row(residual_odd, h_in, gamma, pre, rms_norm_eps, count - 1, wave)
    T.copy(h_in, y[first_row + count - 2 : first_row + count, :])
    for pair in T.Serial(count // 2 - 1):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(new_residual[wave, row + 1 - wave * new_residual.shape[1], :, :], residual_odd[wave % 2, :, :])
        compute_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, local_row, wave)
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < count // 2 - 1:
            T.copy(new_residual[wave, row + 1 - wave * new_residual.shape[1], :, :], x2[wave % 2, :, :])
        compute_epilogue_row(residual_odd, h_in, gamma, pre, rms_norm_eps, local_row, wave)
        T.copy(h_in, y[row - 1 : row + 1, :])


def grid_program(waves: int, low: int, sinkhorn_iters: int):
    tokens = T.dynamic("tokens")
    grid = T.dynamic("grid")

    @T.prim_func
    def main(
        x: T.Tensor((tokens, HIDDEN_SIZE), "bfloat16"),
        residual: T.Tensor((tokens, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        post_mix: T.Tensor((tokens, HC_MULT), "float32"),
        comb_res_mix: T.Tensor((tokens, HC_MULT, HC_MULT), "float32"),
        fn: T.Tensor((PROJECTION_COLS, REDUCTION_SIZE), "bfloat16"),
        new_residual: T.Tensor((waves, grid, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        mix_scales: T.Tensor((3,), "float32"),
        mix_bases: T.Tensor((PROJECTION_ROWS,), "float32"),
        norm_weight: T.Tensor((HIDDEN_SIZE,), "float32"),
        new_post_mix: T.Tensor((tokens, HC_MULT), "float32"),
        new_comb_res_mix: T.Tensor((tokens, HC_MULT, HC_MULT), "float32"),
        y: T.Tensor((tokens, HIDDEN_SIZE), "bfloat16"),
        rms_norm_eps: T.float32,
        hc_norm_eps: T.float32,
        hc_pre_eps: T.float32,
        hc_post_scale: T.float32,
        sinkhorn_eps: T.float32,
    ):
        with T.MixedKernel(CORES, sids=2) as (core, sid):
            # Each core consumes low or low + STEP rows per grid.
            # Both vector subcores must have a whole number of row pairs.
            extra = (grid - low * CORES) // STEP
            start = core * low + T.min(core, extra) * STEP
            live = low + (T.min(core + 1, extra) - T.min(core, extra)) * STEP
            count = live // 2
            first = start + sid * count
            final = first + (waves - 1) * grid
            x_tile = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            x_odd = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            residual_tile = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            residual_odd = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            post = T.alloc_shared((16, HC_MULT), "float32")
            post_comb = T.alloc_shared((16, HC_MULT, HC_MULT), "float32")
            # Two banks, one even and one odd row per bank.
            x2 = residual_tile
            h_in = T.alloc_shared((2, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            parts = T.alloc_shared((4, 16, PROJECTION_COLS), "float32")
            rms_history = T.alloc_shared((3, 16), "float32")
            pre = T.alloc_shared((16, HC_MULT), "float32")
            sink_values = T.alloc_shared((HC_MULT, 64), "float32")
            sink_output = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            a_l1 = T.alloc_l1((32, GEMM_K), "bfloat16")
            b_l1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            accum = T.alloc_l0c((2, 32, PROJECTION_COLS), "float32")
            pinned = T.alloc_l1((PERSIST, PROJECTION_COLS, GEMM_K), "bfloat16")
            T.annotate_buffer_versions({a_l1: 2, b_l1: 3, pinned: 1})
            # Load each pinned slice once, including all four heads.
            for slot in T.Serial(PERSIST):
                for head in T.Unroll(HC_MULT):
                    T.copy(
                        fn[
                            :PROJECTION_ROWS,
                            head * HIDDEN_SIZE + (slot + OFFSET) * TILE : head * HIDDEN_SIZE
                            + (slot + OFFSET + 1) * TILE,
                        ],
                        pinned[slot, :PROJECTION_ROWS, head * TILE : (head + 1) * TILE],
                    )

            T.copy(mix_scales, scales)
            T.copy(mix_bases, bases)
            T.copy(norm_weight, gamma)
            with T.SimtVF(threads=128):
                for lane in T.Parallel(64):
                    shift_indices[0, lane] = lane // 2 * 2 + (lane + 1) % 2
                    shift_indices[2, lane] = lane // 4 * 4 + 3 - lane % 4
                    shift_indices[1, lane] = lane // 4 * 4 + (lane + 2) % 4

            emit_post_wave(
                first,
                count,
                0,
                x,
                residual,
                post_mix,
                comb_res_mix,
                new_residual,
                x_tile,
                residual_tile,
                x_odd,
                residual_odd,
                post,
                post_comb,
                rms_history,
            )
            for wave in T.Serial(waves):
                project(start, live, new_residual, fn, wave, parts, a_l1, b_l1, accum, pinned)
                if wave > 0:
                    emit_epilogue_wave(
                        first,
                        count,
                        wave - 1,
                        new_residual,
                        new_post_mix,
                        new_comb_res_mix,
                        y,
                        rms_norm_eps,
                        hc_norm_eps,
                        hc_pre_eps,
                        hc_post_scale,
                        x2,
                        residual_odd,
                        h_in,
                        gamma,
                        parts,
                        pre,
                        scales,
                        bases,
                        rms_history,
                        sink_values,
                    )
                    flush(
                        count,
                        first,
                        new_comb_res_mix,
                        sink_values,
                        sink_output,
                        shift_indices,
                        sinkhorn_eps,
                        sinkhorn_iters,
                    )
                if wave + 1 < waves:
                    emit_post_wave(
                        first + grid,
                        count,
                        wave + 1,
                        x,
                        residual,
                        post_mix,
                        comb_res_mix,
                        new_residual,
                        x_tile,
                        residual_tile,
                        x_odd,
                        residual_odd,
                        post,
                        post_comb,
                        rms_history,
                    )
            emit_epilogue_wave(
                final,
                count,
                waves - 1,
                new_residual,
                new_post_mix,
                new_comb_res_mix,
                y,
                rms_norm_eps,
                hc_norm_eps,
                hc_pre_eps,
                hc_post_scale,
                x2,
                residual_odd,
                h_in,
                gamma,
                parts,
                pre,
                scales,
                bases,
                rms_history,
                sink_values,
            )
            flush(count, final, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)

    return main


SUB_ROWS = WAVE_ROWS // CORES


@T.macro
def pulse_flush(count, first, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters):
    normalize(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)
    with T.SimtVF(threads=SUB_ROWS * HC_MULT * HC_MULT):
        for local_row, i, j in T.Parallel(SUB_ROWS, HC_MULT, HC_MULT):
            if local_row < count:
                diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
                if sinkhorn_iters > 0:
                    new_comb_res_mix[first + local_row, i, j] = sink_output[diag, local_row * HC_MULT + j]
                else:
                    new_comb_res_mix[first + local_row, i, j] = sink_values[diag, local_row * HC_MULT + i]


@T.macro
def pulse_compute_post_row(x_tile, residual_tile, post, comb, rms_history, wave, local_row):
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
                for input_head in T.Unroll(HC_MULT):
                    source = T.simd.vcvt(
                        T.simd.vld(residual_tile[wave % 2, input_head, vector * 64], dist="UNPK_B16"),
                        "float32",
                        mask=bf16_mask,
                    )
                    for output_head in T.Unroll(HC_MULT):
                        T.simd.vmula(
                            values[output_head],
                            source,
                            comb_regs[input_head * HC_MULT + output_head],
                            mask=fp32_mask,
                        )
                # Finish all four FP32 accumulations before rounding and storing.
                for output_head in T.Unroll(HC_MULT):
                    T.simd.vmula(square_acc[output_head], values[output_head], values[output_head], mask=fp32_mask)
                for output_head in T.Unroll(HC_MULT):
                    rounded = T.simd.vcvt(values[output_head], "bfloat16", mask=bf16_mask)
                    T.simd.vsts(
                        residual_tile[wave % 2, output_head, vector * 64],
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
def pulse_emit_post_wave(
    first_row,
    count,
    wave,
    x,
    residual,
    post_mix,
    comb_res_mix,
    new_residual,
    x_tile,
    residual_tile,
    x_odd,
    residual_odd,
    post,
    comb,
    rms_history,
):
    T.copy(x[first_row, :], x_tile[0, :])
    T.copy(residual[first_row, :, :], residual_tile[wave % 2, :, :])
    T.copy(post_mix[first_row : first_row + count, :], post[:count, :])
    T.copy(comb_res_mix[first_row : first_row + count, :, :], comb[:count, :, :])
    # Keep the slots distinct so the next DMA has no dependency on
    # the current vector computation. Only the final even prefetch is masked.
    for pair in T.Serial(count // 2):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(x[row + 1, :], x_odd[0, :])
        T.copy(residual[row + 1, :, :], residual_odd[wave % 2, :, :])
        pulse_compute_post_row(x_tile, residual_tile, post, comb, rms_history, wave, local_row)
        T.copy(
            residual_tile[wave % 2, :, :],
            new_residual[wave, row - wave * new_residual.shape[1], :, :],
            l2_cache_ctrl="NORMAL_LV",
        )
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < count // 2:
            T.copy(x[row + 1, :], x_tile[0, :])
            T.copy(residual[row + 1, :, :], residual_tile[wave % 2, :, :])
        pulse_compute_post_row(x_odd, residual_odd, post, comb, rms_history, wave, local_row)
        T.copy(
            residual_odd[wave % 2, :, :],
            new_residual[wave, row - wave * new_residual.shape[1], :, :],
            l2_cache_ctrl="NORMAL_LV",
        )


@T.macro
def pulse_emit_epilogue_wave(
    first_row,
    count,
    wave,
    new_residual,
    new_post_mix,
    new_comb_res_mix,
    y,
    rms_norm_eps,
    hc_norm_eps,
    hc_pre_eps,
    hc_post_scale,
    x2,
    residual_odd,
    h_in,
    gamma,
    parts,
    pre,
    scales,
    bases,
    rms_history,
    sink_values,
):
    with T.SimtVF(threads=SUB_ROWS * HC_MULT * HC_MULT):
        for local_row, i, j in T.Parallel(SUB_ROWS, HC_MULT, HC_MULT):
            if local_row < count:
                inv = T.rsqrt(rms_history[wave % 3, local_row] / REDUCTION_SIZE + hc_norm_eps)
                index = 2 * HC_MULT + i * HC_MULT + j
                coeff = parts[2 * wave, local_row, index] + parts[2 * wave + 1, local_row, index]
                sink_values[(i + j) % 2 + ((i // 2 + j // 2) % 2) * 2, local_row * HC_MULT + i] = (
                    coeff * inv * scales[2] + bases[index]
                )
                if i == 0:
                    coef0 = parts[2 * wave, local_row, j] + parts[2 * wave + 1, local_row, j]
                    coef1 = parts[2 * wave, local_row, j + HC_MULT] + parts[2 * wave + 1, local_row, j + HC_MULT]
                    pre[local_row, j] = 1.0 / (1.0 + T.exp(-(coef0 * inv * scales[0] + bases[j]))) + hc_pre_eps
                    new_post_mix[first_row + local_row, j] = hc_post_scale / (
                        1.0 + T.exp(-(coef1 * inv * scales[1] + bases[j + HC_MULT]))
                    )
        T.sync_threads()
    # Finish the last two Post rows directly from the two live slots.
    # Refilling the even slot overlaps processing the last odd row.
    compute_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, count - 2, wave)
    T.copy(new_residual[wave, first_row - wave * new_residual.shape[1], :, :], x2[wave % 2, :, :])
    compute_epilogue_row(residual_odd, h_in, gamma, pre, rms_norm_eps, count - 1, wave)
    T.copy(h_in, y[first_row + count - 2 : first_row + count, :])
    for pair in T.Serial(count // 2 - 1):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(new_residual[wave, row + 1 - wave * new_residual.shape[1], :, :], residual_odd[wave % 2, :, :])
        compute_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, local_row, wave)
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < count // 2 - 1:
            T.copy(new_residual[wave, row + 1 - wave * new_residual.shape[1], :, :], x2[wave % 2, :, :])
        compute_epilogue_row(residual_odd, h_in, gamma, pre, rms_norm_eps, local_row, wave)
        T.copy(h_in, y[row - 1 : row + 1, :])


def full_grid_program(waves: int, low: int, sinkhorn_iters: int):
    tokens = T.dynamic("tokens")
    grid = T.dynamic("grid")

    @T.prim_func
    def main(
        x: T.Tensor((tokens, HIDDEN_SIZE), "bfloat16"),
        residual: T.Tensor((tokens, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        post_mix: T.Tensor((tokens, HC_MULT), "float32"),
        comb_res_mix: T.Tensor((tokens, HC_MULT, HC_MULT), "float32"),
        fn: T.Tensor((PROJECTION_COLS, REDUCTION_SIZE), "bfloat16"),
        new_residual: T.Tensor((waves, grid, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        mix_scales: T.Tensor((3,), "float32"),
        mix_bases: T.Tensor((PROJECTION_ROWS,), "float32"),
        norm_weight: T.Tensor((HIDDEN_SIZE,), "float32"),
        new_post_mix: T.Tensor((tokens, HC_MULT), "float32"),
        new_comb_res_mix: T.Tensor((tokens, HC_MULT, HC_MULT), "float32"),
        y: T.Tensor((tokens, HIDDEN_SIZE), "bfloat16"),
        rms_norm_eps: T.float32,
        hc_norm_eps: T.float32,
        hc_pre_eps: T.float32,
        hc_post_scale: T.float32,
        sinkhorn_eps: T.float32,
    ):
        with T.MixedKernel(CORES, sids=2) as (core, sid):
            # Each core consumes low or low + STEP rows per grid.
            # Both vector subcores must have a whole number of row pairs.
            extra = (grid - low * CORES) // STEP
            start = core * low + T.min(core, extra) * STEP
            live = low + (T.min(core + 1, extra) - T.min(core, extra)) * STEP
            count = live // 2
            first = start + sid * count
            final = first + (waves - 1) * grid
            x_tile = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            x_odd = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            residual_tile = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            residual_odd = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            post = T.alloc_shared((SUB_ROWS, HC_MULT), "float32")
            post_comb = T.alloc_shared((SUB_ROWS, HC_MULT, HC_MULT), "float32")
            # Two banks, one even and one odd row per bank.
            x2 = residual_tile
            h_in = T.alloc_shared((2, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            parts = T.alloc_shared((4, SUB_ROWS, PROJECTION_COLS), "float32")
            rms_history = T.alloc_shared((3, SUB_ROWS), "float32")
            pre = T.alloc_shared((SUB_ROWS, HC_MULT), "float32")
            sink_values = T.alloc_shared((HC_MULT, 64), "float32")
            sink_output = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            a_l1 = T.alloc_l1((32, GEMM_K), "bfloat16")
            b_l1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            accum = T.alloc_l0c((2, 32, PROJECTION_COLS), "float32")
            pinned = T.alloc_l1((PERSIST, PROJECTION_COLS, GEMM_K), "bfloat16")
            T.annotate_buffer_versions({a_l1: 2, b_l1: 3, pinned: 1})
            # Load each pinned slice once, including all four heads.
            for slot in T.Serial(PERSIST):
                for head in T.Unroll(HC_MULT):
                    T.copy(
                        fn[
                            :PROJECTION_ROWS,
                            head * HIDDEN_SIZE + (slot + OFFSET) * TILE : head * HIDDEN_SIZE
                            + (slot + OFFSET + 1) * TILE,
                        ],
                        pinned[slot, :PROJECTION_ROWS, head * TILE : (head + 1) * TILE],
                    )

            T.copy(mix_scales, scales)
            T.copy(mix_bases, bases)
            T.copy(norm_weight, gamma)
            with T.SimtVF(threads=128):
                for lane in T.Parallel(64):
                    shift_indices[0, lane] = lane // 2 * 2 + (lane + 1) % 2
                    shift_indices[2, lane] = lane // 4 * 4 + 3 - lane % 4
                    shift_indices[1, lane] = lane // 4 * 4 + (lane + 2) % 4

            pulse_emit_post_wave(
                first,
                count,
                0,
                x,
                residual,
                post_mix,
                comb_res_mix,
                new_residual,
                x_tile,
                residual_tile,
                x_odd,
                residual_odd,
                post,
                post_comb,
                rms_history,
            )
            for wave in T.Serial(waves):
                project(start, live, new_residual, fn, wave, parts, a_l1, b_l1, accum, pinned)
                if wave > 0:
                    pulse_emit_epilogue_wave(
                        first,
                        count,
                        wave - 1,
                        new_residual,
                        new_post_mix,
                        new_comb_res_mix,
                        y,
                        rms_norm_eps,
                        hc_norm_eps,
                        hc_pre_eps,
                        hc_post_scale,
                        x2,
                        residual_odd,
                        h_in,
                        gamma,
                        parts,
                        pre,
                        scales,
                        bases,
                        rms_history,
                        sink_values,
                    )
                    pulse_flush(
                        count,
                        first,
                        new_comb_res_mix,
                        sink_values,
                        sink_output,
                        shift_indices,
                        sinkhorn_eps,
                        sinkhorn_iters,
                    )
                if wave + 1 < waves:
                    pulse_emit_post_wave(
                        first + grid,
                        count,
                        wave + 1,
                        x,
                        residual,
                        post_mix,
                        comb_res_mix,
                        new_residual,
                        x_tile,
                        residual_tile,
                        x_odd,
                        residual_odd,
                        post,
                        post_comb,
                        rms_history,
                    )
            pulse_emit_epilogue_wave(
                final,
                count,
                waves - 1,
                new_residual,
                new_post_mix,
                new_comb_res_mix,
                y,
                rms_norm_eps,
                hc_norm_eps,
                hc_pre_eps,
                hc_post_scale,
                x2,
                residual_odd,
                h_in,
                gamma,
                parts,
                pre,
                scales,
                bases,
                rms_history,
                sink_values,
            )
            pulse_flush(
                count, final, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters
            )

    return main
