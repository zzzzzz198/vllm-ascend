# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tilelang.ascend.language as T

from .common import GEMM_K, buffered_even, buffered_odd, flush, preload_post_row
from .double import issue_gemm as issue_short
from .double import stage_a_b as stage_short
from .projection import HC_MULT, HIDDEN_SIZE, PROJECTION_COLS, PROJECTION_ROWS, REDUCTION_SIZE

TILE = GEMM_K // HC_MULT

HALF = HIDDEN_SIZE // TILE // 2

PERSIST = 2

OFFSET = 2


@T.macro
def weight(k, fn, dst):
    for head in T.Unroll(HC_MULT):
        T.copy(
            fn[:PROJECTION_ROWS, head * HIDDEN_SIZE + k * TILE : head * HIDDEN_SIZE + (k + 1) * TILE],
            dst[:PROJECTION_ROWS, head * TILE : (head + 1) * TILE],
        )


@T.macro
def stage_a_b(k, block_rows, row_start, new_residual, fn, a_l1, b_l1, c_l1, wave):
    # The first wave starts with B[4:6] ready. The second finishes with
    # B[14:16] still in that bank. Only ten streamed slices in each wave.
    if k >= 6 - wave * 2 and k < HALF * 2 - wave * 2:
        if wave == 0:
            weight(k, fn, b_l1)
        else:
            weight(k, fn, c_l1)
    for head in T.Unroll(HC_MULT):
        T.copy(
            new_residual[row_start : row_start + block_rows, head, k * TILE : (k + 1) * TILE],
            a_l1[:block_rows, head * TILE : (head + 1) * TILE],
            l2_cache_ctrl="NORMAL_LV",
        )


@T.macro
def issue_gemm(k, a_l1, leading, trailing, accum, pinned, wave):
    if k < 2:
        T.gemm(a_l1[:, :], leading[:, :], accum[k // HALF, :, :], transpose_B=True, clear_accum=(k % HALF == 0))
    elif k < 4:
        T.gemm(
            a_l1[:, :], pinned[k - OFFSET, :, :], accum[k // HALF, :, :], transpose_B=True, clear_accum=(k % HALF == 0)
        )
    elif k >= HALF * 2 - 2 or wave == 0:
        T.gemm(a_l1[:, :], trailing[:, :], accum[k // HALF, :, :], transpose_B=True, clear_accum=(k % HALF == 0))
    else:
        T.gemm(a_l1[:, :], leading[:, :], accum[k // HALF, :, :], transpose_B=True, clear_accum=(k % HALF == 0))


@T.macro
def project(aiv_rows, row_start, new_residual, fn, wave, parts, a0, b0, a1, b1, accum, pinned, c0, c1):
    block_rows = 2 * aiv_rows
    stage_a_b(0, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    for pair0 in T.Serial(8):
        issue_gemm((pair0 + 0) * 2, a0, c0, b0, accum, pinned, wave)
        stage_a_b((pair0 + 0) * 2 + 1, block_rows, row_start, new_residual, fn, a1, b1, c1, wave)
        issue_gemm((pair0 + 0) * 2 + 1, a1, c1, b1, accum, pinned, wave)
        if (pair0 + 0) + 1 < HALF:
            stage_a_b((pair0 + 0) * 2 + 2, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    # Transfer the live rows in two equal halves. Both physical
    # accumulators use a 32-row pitch, including for 24 live rows.
    for part in T.Unroll(2):
        T.dual_copy(accum[part, :block_rows, :PROJECTION_COLS], parts[wave * 2 + part, :aiv_rows, :PROJECTION_COLS])


def make_epilogue(odd_row=buffered_odd, staged=False):
    """The balanced schedule reuses the first half of the staging buffer for gamma."""

    @T.macro
    def emit_epilogue_wave(
        first_row,
        aiv_rows,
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
        even_state,
        work0,
        work1,
    ):
        # The first half of the group computes pre, the other half computes post.
        # Each lane also supplies two entries for the diagonal Sinkhorn layout.
        # Use the same sequence of barriers for every lane.
        with T.SimtVF(threads=aiv_rows * 2 * HC_MULT):
            for half, local_row, j in T.Parallel(2, aiv_rows, HC_MULT):
                inv = T.rsqrt(rms_history[wave % 3, local_row] / REDUCTION_SIZE + hc_norm_eps)
                for bit in T.Unroll(2):
                    i = half * 2 + bit
                    index = 2 * HC_MULT + i * HC_MULT + j
                    coeff = parts[2 * wave, local_row, index] + parts[2 * wave + 1, local_row, index]
                    sink_values[(i + j) % 2 + ((i // 2 + j // 2) % 2) * 2, local_row * HC_MULT + i] = (
                        coeff * inv * scales[2] + bases[index]
                    )
                col = half * HC_MULT + j
                value = parts[2 * wave, local_row, col] + parts[2 * wave + 1, local_row, col]
                num = T.if_then_else(half == 0, T.float32(1.0), hc_post_scale)
                eps = T.if_then_else(half == 0, hc_pre_eps, T.float32(0.0))
                pre[half * aiv_rows + local_row, j] = (
                    num / (1.0 + T.exp(-(value * inv * scales[half] + bases[col]))) + eps
                )
            T.sync_threads()
        T.copy(pre[aiv_rows : 2 * aiv_rows, :], new_post_mix[first_row : first_row + aiv_rows, :])
        # The selected residual buffers have one slot each.
        # Finish the last two Post rows directly from the two live slots.
        # Refilling the even slot overlaps processing the last odd row.
        buffered_even(x2, h_in, gamma, pre, rms_norm_eps, aiv_rows - 2, even_state, work0, work1)
        T.copy(new_residual[first_row, :, :], x2[0, :, :])
        odd_row(residual_odd, h_in, gamma, pre, rms_norm_eps, aiv_rows - 1, even_state, work0, work1)
        T.copy(h_in[2:, :] if staged else h_in, y[first_row + aiv_rows - 2 : first_row + aiv_rows, :])
        for pair in T.Serial(aiv_rows // 2 - 1):
            local_row = pair * 2
            row = first_row + local_row
            T.copy(new_residual[row + 1, :, :], residual_odd[0, :, :])
            buffered_even(x2, h_in, gamma, pre, rms_norm_eps, local_row, even_state, work0, work1)
            local_row = pair * 2 + 1
            row = first_row + local_row
            if pair + 1 < aiv_rows // 2 - 1:
                T.copy(new_residual[row + 1, :, :], x2[0, :, :])
            odd_row(residual_odd, h_in, gamma, pre, rms_norm_eps, local_row, even_state, work0, work1)
            T.copy(h_in[2:, :] if staged else h_in, y[row - 1 : row + 1, :])

    return emit_epilogue_wave


emit_epilogue_wave = make_epilogue()


# Short waves keep three weight slices resident and split the K loop
# into prologue, steady state and tail. Larger waves fit two slices.
@T.macro
def project_short(aiv_rows, row_start, new_residual, fn, wave, parts, a0, b0, a1, b1, accum, pinned, c0, c1):
    block_rows = 2 * aiv_rows
    stage_short(0, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    for pair0 in T.Serial(2):
        issue_short((pair0 + 0) * 2, a0, c0, b0, accum, pinned, wave)
        stage_short((pair0 + 0) * 2 + 1, block_rows, row_start, new_residual, fn, a1, b1, c1, wave)
        issue_short((pair0 + 0) * 2 + 1, a1, c1, b1, accum, pinned, wave)
        if (pair0 + 0) + 1 < HALF:
            stage_short((pair0 + 0) * 2 + 2, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    for pair2 in T.Serial(5):
        issue_short((pair2 + 2) * 2, a0, c0, b0, accum, pinned, wave)
        stage_short((pair2 + 2) * 2 + 1, block_rows, row_start, new_residual, fn, a1, b1, c1, wave)
        issue_short((pair2 + 2) * 2 + 1, a1, c1, b1, accum, pinned, wave)
        if (pair2 + 2) + 1 < HALF:
            stage_short((pair2 + 2) * 2 + 2, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    for pair7 in T.Serial(1):
        issue_short((pair7 + 7) * 2, a0, c0, b0, accum, pinned, wave)
        stage_short((pair7 + 7) * 2 + 1, block_rows, row_start, new_residual, fn, a1, b1, c1, wave)
        issue_short((pair7 + 7) * 2 + 1, a1, c1, b1, accum, pinned, wave)
        if (pair7 + 7) + 1 < HALF:
            stage_short((pair7 + 7) * 2 + 2, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    # The physical pitch stays at 16 rows in both waves.
    for part in T.Unroll(2):
        T.dual_copy(accum[part, :block_rows, :PROJECTION_COLS], parts[wave * 2 + part, :aiv_rows, :PROJECTION_COLS])


@T.macro
def post_full(
    first_row,
    aiv_rows,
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
    out_even,
    out_odd,
    post,
    comb,
    rms_history,
):
    T.copy(x[first_row, :], x_tile[0, :])
    T.copy(residual[first_row, :, :], residual_tile[0, :, :])
    T.copy(post_mix[first_row : first_row + aiv_rows, :], post[:aiv_rows, :])
    T.copy(comb_res_mix[first_row : first_row + aiv_rows, :, :], comb[:aiv_rows, :, :])
    # Keep the slots distinct so the next DMA has no dependency on
    # the current vector computation. Only the final even prefetch is masked.
    for pair in T.Serial(aiv_rows // 2):
        local_row = pair * 2
        row = first_row + local_row
        T.copy(x[row + 1, :], x_odd[0, :])
        T.copy(residual[row + 1, :, :], residual_odd[0, :, :])
        preload_post_row(x_tile, residual_tile, out_even, post, comb, rms_history, wave, local_row)
        T.copy(out_even[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")
        local_row = pair * 2 + 1
        row = first_row + local_row
        if pair + 1 < aiv_rows // 2:
            T.copy(x[row + 1, :], x_tile[0, :])
            T.copy(residual[row + 1, :, :], residual_tile[0, :, :])
        preload_post_row(x_odd, residual_odd, out_odd, post, comb, rms_history, wave, local_row)
        T.copy(out_odd[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")


def band_program(kind, tokens, m0, m1, band, sinkhorn_iters):
    """Specialize the input boundary and L1 residency before tracing the mixed kernel."""
    short = kind == "paired"
    capacity = 16 if short else 32
    pinned_count = 3 if short else 2
    next_weight = 6 if short else 4
    project_wave = project_short if short else project
    pitch = m0 + m1
    padded_rows = (tokens + pitch - 1) // pitch * pitch
    if not (0 < m0 <= m1 <= capacity and tokens % 4 == 0 and padded_rows % (pitch * band) == 0):
        raise ValueError("Invalid two-wave pitch")
    if kind == "edge" and padded_rows - tokens != m1 // 2:
        raise ValueError("Edge schedules require one missing vector group")
    if kind == "repeated" and padded_rows != tokens:
        raise ValueError("Repeated schedules require full waves")
    r0, r1 = m0 // 2, m1 // 2
    aiv_rows = max(r0, r1)

    @T.macro
    def post_tail(
        first_row,
        aiv_rows,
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
        out_even,
        out_odd,
        post,
        comb,
        rms_history,
    ):
        if wave == 0 or padded_rows == tokens:
            T.copy(x[first_row, :], x_tile[0, :])
            T.copy(residual[first_row, :, :], residual_tile[0, :, :])
            T.copy(post_mix[first_row : first_row + aiv_rows, :], post[:aiv_rows, :])
            T.copy(comb_res_mix[first_row : first_row + aiv_rows, :, :], comb[:aiv_rows, :, :])
        else:
            src0 = T.min(first_row, tokens - 2)
            T.copy(x[src0, :], x_tile[0, :])
            T.copy(residual[src0, :, :], residual_tile[0, :, :])
            for u in T.Serial(aiv_rows // 2):
                start = T.min(first_row + u * 2, tokens - 2)
                T.copy(post_mix[start : start + 2, :], post[u * 2 : u * 2 + 2, :])
                T.copy(comb_res_mix[start : start + 2, :, :], comb[u * 2 : u * 2 + 2, :, :])
        # Keep the slots distinct so the next DMA has no dependency on
        # the current vector computation. Only the final even prefetch is masked.
        for pair in T.Serial(aiv_rows // 2):
            local_row = pair * 2
            row = first_row + local_row
            T.copy(x[T.min(row, tokens - 2) + 1, :], x_odd[0, :])
            T.copy(residual[T.min(row, tokens - 2) + 1, :, :], residual_odd[0, :, :])
            preload_post_row(x_tile, residual_tile, out_even, post, comb, rms_history, wave, local_row)
            T.copy(out_even[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")
            local_row = pair * 2 + 1
            row = first_row + local_row
            if pair + 1 < aiv_rows // 2:
                T.copy(x[T.min(row + 1, tokens - 2), :], x_tile[0, :])
                T.copy(residual[T.min(row + 1, tokens - 2), :, :], residual_tile[0, :, :])
            preload_post_row(x_odd, residual_odd, out_odd, post, comb, rms_history, wave, local_row)
            T.copy(out_odd[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")

    @T.macro
    def post_edge(
        first_row,
        aiv_rows,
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
        out_even,
        out_odd,
        post,
        comb,
        rms_history,
    ):
        input_row = T.min(first_row, tokens - aiv_rows)
        T.copy(x[input_row, :], x_tile[0, :])
        T.copy(residual[input_row, :, :], residual_tile[0, :, :])
        T.copy(post_mix[input_row : input_row + aiv_rows, :], post[:aiv_rows, :])
        T.copy(comb_res_mix[input_row : input_row + aiv_rows, :, :], comb[:aiv_rows, :, :])
        # Keep the slots distinct so the next DMA has no dependency on
        # the current vector computation. Only the final even prefetch is masked.
        for pair in T.Serial(aiv_rows // 2):
            local_row = pair * 2
            row = input_row + local_row
            T.copy(x[row + 1, :], x_odd[0, :])
            T.copy(residual[row + 1, :, :], residual_odd[0, :, :])
            preload_post_row(x_tile, residual_tile, out_even, post, comb, rms_history, wave, local_row)
            T.copy(out_even[0, :, :], new_residual[first_row + local_row, :, :], l2_cache_ctrl="NORMAL_LV")
            local_row = pair * 2 + 1
            row = input_row + local_row
            if pair + 1 < aiv_rows // 2:
                T.copy(x[row + 1, :], x_tile[0, :])
                T.copy(residual[row + 1, :, :], residual_tile[0, :, :])
            preload_post_row(x_odd, residual_odd, out_odd, post, comb, rms_history, wave, local_row)
            T.copy(out_odd[0, :, :], new_residual[first_row + local_row, :, :], l2_cache_ctrl="NORMAL_LV")

    emit_post_wave = post_edge if kind == "edge" else post_full if kind == "repeated" else post_tail

    @T.prim_func
    def main(
        x: T.Tensor((tokens, HIDDEN_SIZE), "bfloat16"),
        residual: T.Tensor((tokens, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        post_mix: T.Tensor((tokens, HC_MULT), "float32"),
        comb_res_mix: T.Tensor((tokens, HC_MULT, HC_MULT), "float32"),
        fn: T.Tensor((PROJECTION_COLS, REDUCTION_SIZE), "bfloat16"),
        new_residual: T.Tensor((padded_rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        mix_scales: T.Tensor((3,), "float32"),
        mix_bases: T.Tensor((PROJECTION_ROWS,), "float32"),
        norm_weight: T.Tensor((HIDDEN_SIZE,), "float32"),
        new_post_mix: T.Tensor((padded_rows, HC_MULT), "float32"),
        new_comb_res_mix: T.Tensor((padded_rows, HC_MULT, HC_MULT), "float32"),
        y: T.Tensor((padded_rows, HIDDEN_SIZE), "bfloat16"),
        rms_norm_eps: T.float32,
        hc_norm_eps: T.float32,
        hc_pre_eps: T.float32,
        hc_post_scale: T.float32,
        sinkhorn_eps: T.float32,
    ):
        with T.MixedKernel(padded_rows // (m0 + m1), sids=2) as (core, sid):
            band_start = core // band * band * (m0 + m1)
            start0 = band_start + core % band * m0
            start1 = band_start + band * m0 + core % band * m1
            x_tile = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            x_odd = T.alloc_shared((1, HIDDEN_SIZE), "bfloat16")
            # Each 8 KiB x slot holds 2048 FP32 values after the final Post.
            work0 = T.view(x_tile, (HIDDEN_SIZE // 2,), "float32")
            work1 = T.view(x_odd, (HIDDEN_SIZE // 2,), "float32")
            residual_tile = T.alloc_shared((1, HC_MULT, HIDDEN_SIZE), "bfloat16")
            residual_odd = T.alloc_shared((1, HC_MULT, HIDDEN_SIZE), "bfloat16")
            post = T.alloc_shared((aiv_rows, HC_MULT), "float32")
            post_comb = T.alloc_shared((aiv_rows, HC_MULT, HC_MULT), "float32")
            saved_even = T.alloc_shared((1, HC_MULT, HIDDEN_SIZE), "bfloat16")
            saved_odd = T.alloc_shared((1, HC_MULT, HIDDEN_SIZE), "bfloat16")
            h_in = T.alloc_shared((2, HIDDEN_SIZE), "bfloat16")
            gamma = T.alloc_shared((HIDDEN_SIZE,), "float32")
            parts = T.alloc_shared((4, aiv_rows, PROJECTION_COLS), "float32")
            rms_history = T.alloc_shared((3, aiv_rows), "float32")
            even_state = T.alloc_shared((8,), "float32")
            pre = T.alloc_shared((2 * aiv_rows, HC_MULT), "float32")
            sink_values = T.alloc_shared((HC_MULT, 64), "float32")
            sink_output = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            a0 = T.alloc_l1((capacity, GEMM_K), "bfloat16")
            b0 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            a1 = T.alloc_l1((capacity, GEMM_K), "bfloat16")
            b1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            c0 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            c1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            accum = T.alloc_l0c((2, capacity, PROJECTION_COLS), "float32")
            pinned = T.alloc_l1((pinned_count, PROJECTION_COLS, GEMM_K), "bfloat16")
            T.annotate_buffer_versions({a0: 1, b0: 1, a1: 1, b1: 1, c0: 1, c1: 1, pinned: 1})
            # C contains the first pair until it is consumed by both waves.
            weight(0, fn, c0)
            weight(1, fn, c1)
            for slot in T.Serial(pinned_count):
                for head in T.Unroll(HC_MULT):
                    T.copy(
                        fn[
                            :PROJECTION_ROWS,
                            head * HIDDEN_SIZE + (slot + OFFSET) * TILE : head * HIDDEN_SIZE
                            + (slot + OFFSET + 1) * TILE,
                        ],
                        pinned[slot, :PROJECTION_ROWS, head * TILE : (head + 1) * TILE],
                    )

            weight(next_weight, fn, b0)
            weight(5, fn, b1)
            T.copy(mix_scales, scales)
            T.copy(mix_bases, bases)
            T.copy(norm_weight, gamma)
            with T.SimtVF(threads=128):
                for lane in T.Parallel(64):
                    shift_indices[0, lane] = lane // 2 * 2 + (lane + 1) % 2
                    shift_indices[2, lane] = lane // 4 * 4 + 3 - lane % 4
                    shift_indices[1, lane] = lane // 4 * 4 + (lane + 2) % 4

            # Post 0 borrows the second bank for inputs and keeps its
            # last pair in the first bank. Post 1 works in place in the
            # second bank while the Cube projects the first grid.
            # Each epilogue consumes the saved pair before refilling it.
            # Two explicit projections expose the independent UB destinations.
            first0 = start0 + sid * r0
            first1 = start1 + sid * r1
            emit_post_wave(
                first0,
                r0,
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
                saved_even,
                saved_odd,
                post,
                post_comb,
                rms_history,
            )
            project_wave(r0, start0, new_residual, fn, 0, parts, a0, b0, a1, b1, accum, pinned, c0, c1)
            emit_post_wave(
                first1,
                r1,
                1,
                x,
                residual,
                post_mix,
                comb_res_mix,
                new_residual,
                x_tile,
                residual_tile,
                x_odd,
                residual_odd,
                residual_tile,
                residual_odd,
                post,
                post_comb,
                rms_history,
            )
            project_wave(r1, start1, new_residual, fn, 1, parts, a0, b0, a1, b1, accum, pinned, c0, c1)
            emit_epilogue_wave(
                first0,
                r0,
                0,
                new_residual,
                new_post_mix,
                new_comb_res_mix,
                y,
                rms_norm_eps,
                hc_norm_eps,
                hc_pre_eps,
                hc_post_scale,
                saved_even,
                saved_odd,
                h_in,
                gamma,
                parts,
                pre,
                scales,
                bases,
                rms_history,
                sink_values,
                even_state,
                work0,
                work1,
            )
            flush(r0, first0, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)

            emit_epilogue_wave(
                first1,
                r1,
                1,
                new_residual,
                new_post_mix,
                new_comb_res_mix,
                y,
                rms_norm_eps,
                hc_norm_eps,
                hc_pre_eps,
                hc_post_scale,
                residual_tile,
                residual_odd,
                h_in,
                gamma,
                parts,
                pre,
                scales,
                bases,
                rms_history,
                sink_values,
                even_state,
                work0,
                work1,
            )
            flush(r1, first1, new_comb_res_mix, sink_values, sink_output, shift_indices, sinkhorn_eps, sinkhorn_iters)

    return main
