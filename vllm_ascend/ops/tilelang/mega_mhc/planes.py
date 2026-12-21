# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tilelang.ascend.language as T

from .common import BAND, CORES, CUBE_FLAG_BASE, GEMM_K, STEP, WAVE_ROWS, emit_cube_ready, emit_wait_cube, normalize
from .dynamic import compute_epilogue_row, compute_post_row
from .projection import HC_MULT, HIDDEN_SIZE, PROJECTION_COLS, PROJECTION_ROWS, REDUCTION_SIZE

BLOCK_ROWS = 2 * (WAVE_ROWS // CORES)

GRID_ROWS = CORES * BLOCK_ROWS

AIV_ROWS = BLOCK_ROWS // 2

PERSIST = 3

TILE = GEMM_K // HC_MULT

HALF = HIDDEN_SIZE // TILE // 2

OFFSET = HALF * 2 - PERSIST


@T.macro
def plane_post_row(x_tile, residual_tile, post, comb, rms_history, wave, local_row):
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
                        T.simd.vld(residual_tile[0, input_head, vector * 64], dist="UNPK_B16"),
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
                        residual_tile[0, output_head, vector * 64],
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
def height_emit_post_wave(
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
    T.copy(residual[first_row, :, :], residual_tile[0, :, :])
    T.copy(post_mix[first_row : first_row + count, :], post[:count, :])
    T.copy(comb_res_mix[first_row : first_row + count, :, :], comb[:count, :, :])
    # Keep the slots distinct so the next DMA has no dependency on
    # the current vector computation. Only the final even prefetch is masked.
    for pair in T.Serial(count // 2):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(x[row + 1, :], x_odd[0, :])
        T.copy(residual[row + 1, :, :], residual_odd[0, :, :])
        plane_post_row(x_tile, residual_tile, post, comb, rms_history, wave, local_row)
        T.copy(
            residual_tile[0, :, :],
            new_residual[wave, row - wave * new_residual.shape[1], :, :],
            l2_cache_ctrl="NORMAL_LV",
        )
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < count // 2:
            T.copy(x[row + 1, :], x_tile[0, :])
            T.copy(residual[row + 1, :, :], residual_tile[0, :, :])
        plane_post_row(x_odd, residual_odd, post, comb, rms_history, wave, local_row)
        T.copy(
            residual_odd[0, :, :],
            new_residual[wave, row - wave * new_residual.shape[1], :, :],
            l2_cache_ctrl="NORMAL_LV",
        )


@T.macro
def height_project(plane, row_start, live, scratch, new_residual, fn, partial_mm, a_l1, b_l1, accum, pinned):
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
                    new_residual[plane, row_start : row_start + live, head, k * TILE : (k + 1) * TILE],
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
    # Both 16-column groups in L0C have a physical pitch of 32 rows.
    # Draining only 16 rows makes FIX incorrectly infer a pitch of 16.
    for sid in T.Unroll(2):
        T.copy(
            accum[sid, :BLOCK_ROWS, :PROJECTION_ROWS],
            partial_mm[sid, scratch : scratch + BLOCK_ROWS, :PROJECTION_ROWS],
        )


@T.macro
def plane_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, local_row):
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
def height_emit_epilogue_wave(
    scratch,
    first_row,
    count,
    wave,
    new_residual,
    partial_mm,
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
    mixes,
    inverses,
    pre,
    scales,
    bases,
    rms_history,
    sink_values,
):
    T.copy(new_residual[wave, first_row - wave * new_residual.shape[1], :, :], x2[0, :, :])
    for part in T.Unroll(2):
        T.copy(partial_mm[part, scratch : scratch + count, :], parts[part, :count, :])
    with T.SimtVF(threads=128):
        for r in T.Parallel(AIV_ROWS):
            if r < count:
                inverses[r, 0] = T.rsqrt(rms_history[wave % 3, r] / REDUCTION_SIZE + hc_norm_eps)
        for local_row, q in T.Parallel(AIV_ROWS, PROJECTION_ROWS):
            if local_row < count:
                mixes[local_row, q] = parts[0, local_row, q] + parts[1, local_row, q]
        T.sync_threads()
        for local_row, n in T.Parallel(AIV_ROWS, HC_MULT):
            if local_row < count:
                pre[local_row, n] = (
                    1.0 / (1.0 + T.exp(-(mixes[local_row, n] * inverses[local_row, 0] * scales[0] + bases[n])))
                    + hc_pre_eps
                )
                new_post_mix[first_row + local_row, n] = hc_post_scale / (
                    1.0
                    + T.exp(-(mixes[local_row, n + HC_MULT] * inverses[local_row, 0] * scales[1] + bases[n + HC_MULT]))
                )
        for local_row, i, j in T.Parallel(AIV_ROWS, HC_MULT, HC_MULT):
            if local_row < count:
                index = 2 * HC_MULT + i * HC_MULT + j
                sink_values[(i + j) % 2 + ((i // 2 + j // 2) % 2) * 2, local_row * HC_MULT + i] = (
                    mixes[local_row, index] * inverses[local_row, 0] * scales[2] + bases[index]
                )
        T.sync_threads()
    # Keep the slots distinct so the next DMA has no dependency on
    # the current vector computation. Only the final even prefetch is masked.
    for pair in T.Serial(count // 2):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(new_residual[wave, row + 1 - wave * new_residual.shape[1], :, :], residual_odd[0, :, :])
        plane_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, local_row)
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < count // 2:
            T.copy(new_residual[wave, row + 1 - wave * new_residual.shape[1], :, :], x2[0, :, :])
        plane_epilogue_row(residual_odd, h_in, gamma, pre, rms_norm_eps, local_row)
        T.copy(h_in, y[row - 1 : row + 1, :])


@T.macro
def height_flush(first, count, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters):
    normalize(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)
    with T.SimtVF(threads=128):
        for local_row, i, j in T.Parallel(AIV_ROWS, HC_MULT, HC_MULT):
            if local_row < count:
                diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
                if sinkhorn_iters > 0:
                    new_comb_res_mix[first + local_row, i, j] = sink_output[diag, local_row * HC_MULT + j]
                else:
                    new_comb_res_mix[first + local_row, i, j] = sink_values[diag, local_row * HC_MULT + i]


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
        partial_mm: T.Tensor((2, waves * GRID_ROWS, PROJECTION_COLS), "float32"),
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
            # The first grids are full. At most two pairs per subcore
            # are missing on the final core of the last grid.
            deficit = (core // (CORES - 1)) * (waves * grid - tokens)
            last_count = count - deficit // 2
            final = start + sid * last_count + (waves - 1) * grid
            base = core * BLOCK_ROWS
            sync_scratch = T.alloc_shared((1,), "int32")
            x_tile = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            x_odd = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            residual_tile = T.alloc_shared((1, HC_MULT, HIDDEN_SIZE), "bfloat16")
            residual_odd = T.alloc_shared((1, HC_MULT, HIDDEN_SIZE), "bfloat16")
            post = T.alloc_shared((AIV_ROWS, HC_MULT), "float32")
            post_comb = T.alloc_shared((AIV_ROWS, HC_MULT, HC_MULT), "float32")
            # Separate allocations let the prefetch of an odd row overlap even
            # computation. The epilogue reuses both slots after Post finishes.
            x2 = residual_tile
            h_in = T.alloc_shared((2, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            parts = T.alloc_shared((2, AIV_ROWS, PROJECTION_COLS), "float32")
            mixes = T.alloc_shared((AIV_ROWS, PROJECTION_COLS), "float32")
            inverses = T.alloc_shared((AIV_ROWS, 64), "float32")
            rms_history = T.alloc_shared((3, AIV_ROWS), "float32")
            pre = T.alloc_shared((AIV_ROWS, HC_MULT), "float32")
            sink_values = T.alloc_shared((HC_MULT, 64), "float32")
            sink_output = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            a_l1 = T.alloc_l1((BLOCK_ROWS, GEMM_K), "bfloat16")
            b_l1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            accum = T.alloc_l0c((2, BLOCK_ROWS, PROJECTION_COLS), "float32")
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

            height_emit_post_wave(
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
                if wave + 1 < waves:
                    next_count = count - ((wave + 1) // (waves - 1)) * (deficit // 2)
                    height_emit_post_wave(
                        start + sid * next_count + (wave + 1) * grid,
                        next_count,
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
                    # Only the short final core enters this loop. Fill the
                    # unexposed rows from that lane's last computed BF16 row.
                    # No padded input, coefficient or final output is accessed.
                    for unused in T.Serial(count - next_count):
                        at = start + next_count * 2 + sid * (count - next_count) + unused
                        T.copy(residual_odd[0, :, :], new_residual[wave + 1, at, :, :], l2_cache_ctrl="NORMAL_LV")
                row = start + wave * grid
                height_project(
                    wave, start, live, base + wave * GRID_ROWS, new_residual, fn, partial_mm, a_l1, b_l1, accum, pinned
                )
                emit_cube_ready(row, CUBE_FLAG_BASE + wave % 2, accum, sync_scratch)
                if wave > 0:
                    # Complete the previous grid. Alternate both FIX signals
                    # while the three Post sums are still live in their own slots.
                    previous = first + (wave - 1) * grid
                    emit_wait_cube(previous, CUBE_FLAG_BASE + (wave - 1) % 2, post, sync_scratch)
                    height_emit_epilogue_wave(
                        base + (wave - 1) * GRID_ROWS + sid * count,
                        previous,
                        count,
                        wave - 1,
                        new_residual,
                        partial_mm,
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
                        mixes,
                        inverses,
                        pre,
                        scales,
                        bases,
                        rms_history,
                        sink_values,
                    )
                    height_flush(
                        previous,
                        count,
                        new_comb_res_mix,
                        sink_values,
                        sink_output,
                        shift_indices,
                        sinkhorn_eps,
                        sinkhorn_iters,
                    )
            emit_wait_cube(final, CUBE_FLAG_BASE + (waves - 1) % 2, post, sync_scratch)
            height_emit_epilogue_wave(
                base + (waves - 1) * GRID_ROWS + sid * last_count,
                final,
                last_count,
                waves - 1,
                new_residual,
                partial_mm,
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
                mixes,
                inverses,
                pre,
                scales,
                bases,
                rms_history,
                sink_values,
            )
            height_flush(
                final,
                last_count,
                new_comb_res_mix,
                sink_values,
                sink_output,
                shift_indices,
                sinkhorn_eps,
                sinkhorn_iters,
            )

    return main


PITCH = BAND * BLOCK_ROWS


@T.macro
def wide_project(block, new_residual, fn, partial_mm, a_l1, b_l1, accum, pinned):
    row_start = block * BLOCK_ROWS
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
                    new_residual[row_start : row_start + BLOCK_ROWS, head, k * TILE : (k + 1) * TILE],
                    a_l1[:BLOCK_ROWS, head * TILE : (head + 1) * TILE],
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
    for sid in T.Unroll(2):
        T.copy(
            accum[sid, :BLOCK_ROWS, :PROJECTION_ROWS],
            partial_mm[sid, row_start : row_start + BLOCK_ROWS, :PROJECTION_ROWS],
        )


@T.macro
def wide_flush(first, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters):
    normalize(sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)
    with T.SimtVF(threads=128):
        for local_row, i, j in T.Parallel(AIV_ROWS, HC_MULT, HC_MULT):
            diag = (i + j) % 2 + ((i // 2 + j // 2) % 2) * 2
            if sinkhorn_iters > 0:
                new_comb_res_mix[first + local_row, i, j] = sink_output[diag, local_row * HC_MULT + j]
            else:
                new_comb_res_mix[first + local_row, i, j] = sink_values[diag, local_row * HC_MULT + i]


@T.macro
def retain_emit_post_wave(
    block,
    sid,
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
    first_row = wave * GRID_ROWS + block * BLOCK_ROWS + sid * AIV_ROWS
    T.copy(x[first_row, :], x_tile[0, :])
    T.copy(residual[first_row, :, :], residual_tile[wave % 2, :, :])
    T.copy(post_mix[first_row : first_row + AIV_ROWS, :], post)
    T.copy(comb_res_mix[first_row : first_row + AIV_ROWS, :, :], comb)
    # Keep the slots distinct so the next DMA has no dependency on
    # the current vector computation. Only the final even prefetch is masked.
    for pair in T.Serial(AIV_ROWS // 2):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(x[row + 1, :], x_odd[0, :])
        T.copy(residual[row + 1, :, :], residual_odd[wave % 2, :, :])
        compute_post_row(x_tile, residual_tile, post, comb, rms_history, wave, local_row)
        T.copy(residual_tile[wave % 2, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < AIV_ROWS // 2:
            T.copy(x[row + 1, :], x_tile[0, :])
            T.copy(residual[row + 1, :, :], residual_tile[wave % 2, :, :])
        compute_post_row(x_odd, residual_odd, post, comb, rms_history, wave, local_row)
        T.copy(residual_odd[wave % 2, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")


@T.macro
def retain_emit_epilogue_wave(
    block,
    sid,
    wave,
    new_residual,
    partial_mm,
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
    mixes,
    inverses,
    pre,
    scales,
    bases,
    rms_history,
    sink_values,
):
    first_row = wave * GRID_ROWS + block * BLOCK_ROWS + sid * AIV_ROWS
    T.copy(partial_mm[:, first_row : first_row + AIV_ROWS, :], parts)
    with T.SimtVF(threads=128):
        for r in T.Parallel(AIV_ROWS):
            inverses[r, 0] = T.rsqrt(rms_history[wave % 3, r] / REDUCTION_SIZE + hc_norm_eps)
        for local_row, q in T.Parallel(AIV_ROWS, PROJECTION_ROWS):
            mixes[local_row, q] = parts[0, local_row, q] + parts[1, local_row, q]
        T.sync_threads()
        for local_row, n in T.Parallel(AIV_ROWS, HC_MULT):
            pre[local_row, n] = (
                1.0 / (1.0 + T.exp(-(mixes[local_row, n] * inverses[local_row, 0] * scales[0] + bases[n]))) + hc_pre_eps
            )
            new_post_mix[first_row + local_row, n] = hc_post_scale / (
                1.0 + T.exp(-(mixes[local_row, n + HC_MULT] * inverses[local_row, 0] * scales[1] + bases[n + HC_MULT]))
            )
        for local_row, i, j in T.Parallel(AIV_ROWS, HC_MULT, HC_MULT):
            index = 2 * HC_MULT + i * HC_MULT + j
            sink_values[(i + j) % 2 + ((i // 2 + j // 2) % 2) * 2, local_row * HC_MULT + i] = (
                mixes[local_row, index] * inverses[local_row, 0] * scales[2] + bases[index]
            )
        T.sync_threads()
    # Finish the last two Post rows directly from the two live slots.
    # Refilling the even slot overlaps processing the last odd row.
    compute_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, AIV_ROWS - 2, wave)
    T.copy(new_residual[first_row, :, :], x2[wave % 2, :, :])
    compute_epilogue_row(residual_odd, h_in, gamma, pre, rms_norm_eps, AIV_ROWS - 1, wave)
    T.copy(h_in, y[first_row + AIV_ROWS - 2 : first_row + AIV_ROWS, :])
    for pair in T.Serial(AIV_ROWS // 2 - 1):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(new_residual[row + 1, :, :], residual_odd[wave % 2, :, :])
        compute_epilogue_row(x2, h_in, gamma, pre, rms_norm_eps, local_row, wave)
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < AIV_ROWS // 2 - 1:
            T.copy(new_residual[row + 1, :, :], x2[wave % 2, :, :])
        compute_epilogue_row(residual_odd, h_in, gamma, pre, rms_norm_eps, local_row, wave)
        T.copy(h_in, y[row - 1 : row + 1, :])


def cann_wave_program(tokens, waves, sinkhorn_iters: int):
    @T.prim_func
    def main(
        x: T.Tensor((tokens, HIDDEN_SIZE), "bfloat16"),
        residual: T.Tensor((tokens, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        post_mix: T.Tensor((tokens, HC_MULT), "float32"),
        comb_res_mix: T.Tensor((tokens, HC_MULT, HC_MULT), "float32"),
        fn: T.Tensor((PROJECTION_COLS, REDUCTION_SIZE), "bfloat16"),
        new_residual: T.Tensor((tokens, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        partial_mm: T.Tensor((2, tokens, PROJECTION_COLS), "float32"),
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
            block = core // BAND * BAND * waves + core % BAND
            sync_scratch = T.alloc_shared((1,), "int32")
            x_tile = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            x_odd = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            residual_tile = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            residual_odd = T.alloc_shared((2, HC_MULT, HIDDEN_SIZE), "bfloat16")
            post = T.alloc_shared((AIV_ROWS, HC_MULT), "float32")
            post_comb = T.alloc_shared((AIV_ROWS, HC_MULT, HC_MULT), "float32")
            # Two banks, one even and one odd row per bank.
            x2 = residual_tile
            h_in = T.alloc_shared((2, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            parts = T.alloc_shared((2, AIV_ROWS, PROJECTION_COLS), "float32")
            mixes = T.alloc_shared((AIV_ROWS, PROJECTION_COLS), "float32")
            inverses = T.alloc_shared((AIV_ROWS, 64), "float32")
            rms_history = T.alloc_shared((3, AIV_ROWS), "float32")
            pre = T.alloc_shared((AIV_ROWS, HC_MULT), "float32")
            sink_values = T.alloc_shared((HC_MULT, 64), "float32")
            sink_output = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            a_l1 = T.alloc_l1((BLOCK_ROWS, GEMM_K), "bfloat16")
            b_l1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            accum = T.alloc_l0c((2, BLOCK_ROWS, PROJECTION_COLS), "float32")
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

            # Project wave w while the vector cores finish w-1, then start
            # w+1. These two vector steps share a bank, so the order matters.
            # The final pair of each Post stays live until its epilogue.
            retain_emit_post_wave(
                block,
                sid,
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
                wide_project(block + wave * BAND, new_residual, fn, partial_mm, a_l1, b_l1, accum, pinned)
                emit_cube_ready(wave * PITCH + block * BLOCK_ROWS, CUBE_FLAG_BASE + wave % 2, accum, sync_scratch)
                if wave > 0:
                    emit_wait_cube(
                        (wave - 1) * PITCH + block * BLOCK_ROWS + sid * AIV_ROWS,
                        CUBE_FLAG_BASE + (wave - 1) % 2,
                        post,
                        sync_scratch,
                    )
                    retain_emit_epilogue_wave(
                        block + (wave - 1) * (BAND - CORES),
                        sid,
                        wave - 1,
                        new_residual,
                        partial_mm,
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
                        mixes,
                        inverses,
                        pre,
                        scales,
                        bases,
                        rms_history,
                        sink_values,
                    )
                    wide_flush(
                        (wave - 1) * PITCH + block * BLOCK_ROWS + sid * AIV_ROWS,
                        new_comb_res_mix,
                        sink_values,
                        sink_output,
                        shift_indices,
                        sinkhorn_eps,
                        sinkhorn_iters,
                    )

                if wave + 1 < waves:
                    retain_emit_post_wave(
                        block + (wave + 1) * (BAND - CORES),
                        sid,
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

            first = block * BLOCK_ROWS + sid * AIV_ROWS
            emit_wait_cube(first + (waves - 1) * PITCH, CUBE_FLAG_BASE + (waves - 1) % 2, post, sync_scratch)
            retain_emit_epilogue_wave(
                block + (waves - 1) * (BAND - CORES),
                sid,
                waves - 1,
                new_residual,
                partial_mm,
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
                mixes,
                inverses,
                pre,
                scales,
                bases,
                rms_history,
                sink_values,
            )
            wide_flush(
                first + (waves - 1) * PITCH,
                new_comb_res_mix,
                sink_values,
                sink_output,
                shift_indices,
                sinkhorn_eps,
                sinkhorn_iters,
            )

    return main
