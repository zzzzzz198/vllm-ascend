# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tilelang.ascend.language as T

from .common import GEMM_K, buffered_even, buffered_odd, flush, preload_post_row
from .projection import HC_MULT, HIDDEN_SIZE, PROJECTION_COLS, PROJECTION_ROWS, REDUCTION_SIZE

TILE = GEMM_K // HC_MULT

HALF = HIDDEN_SIZE // TILE // 2

PERSIST = 3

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
    if k >= 7:
        weight(k, fn, b_l1)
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
    elif k < OFFSET + PERSIST:
        T.gemm(
            a_l1[:, :], pinned[k - OFFSET, :, :], accum[k // HALF, :, :], transpose_B=True, clear_accum=(k % HALF == 0)
        )
    else:
        T.gemm(a_l1[:, :], trailing[:, :], accum[k // HALF, :, :], transpose_B=True, clear_accum=(k % HALF == 0))


@T.macro
def project(aiv_rows, row_start, new_residual, fn, wave, parts, a0, b0, a1, b1, accum, pinned, c0, c1):
    block_rows = 2 * aiv_rows
    stage_a_b(0, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    for pair0 in T.Serial(2):
        issue_gemm((pair0 + 0) * 2, a0, c0, b0, accum, pinned, wave)
        stage_a_b((pair0 + 0) * 2 + 1, block_rows, row_start, new_residual, fn, a1, b1, c1, wave)
        issue_gemm((pair0 + 0) * 2 + 1, a1, c1, b1, accum, pinned, wave)
        if (pair0 + 0) + 1 < HALF:
            stage_a_b((pair0 + 0) * 2 + 2, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    for pair2 in T.Serial(5):
        issue_gemm((pair2 + 2) * 2, a0, c0, b0, accum, pinned, wave)
        stage_a_b((pair2 + 2) * 2 + 1, block_rows, row_start, new_residual, fn, a1, b1, c1, wave)
        issue_gemm((pair2 + 2) * 2 + 1, a1, c1, b1, accum, pinned, wave)
        if (pair2 + 2) + 1 < HALF:
            stage_a_b((pair2 + 2) * 2 + 2, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    for pair7 in T.Serial(1):
        issue_gemm((pair7 + 7) * 2, a0, c0, b0, accum, pinned, wave)
        stage_a_b((pair7 + 7) * 2 + 1, block_rows, row_start, new_residual, fn, a1, b1, c1, wave)
        issue_gemm((pair7 + 7) * 2 + 1, a1, c1, b1, accum, pinned, wave)
        if (pair7 + 7) + 1 < HALF:
            stage_a_b((pair7 + 7) * 2 + 2, block_rows, row_start, new_residual, fn, a0, b0, c0, wave)
    # The physical pitch stays at 16 rows.
    for part in T.Unroll(2):
        T.dual_copy(accum[part, :block_rows, :PROJECTION_COLS], parts[wave * 2 + part, :aiv_rows, :PROJECTION_COLS])


def cann_wave_program(tokens, m0, sinkhorn_iters: int):
    if not (m0 in (12, 16) and tokens > 0 and tokens % 4 == 0):
        raise ValueError("Expected aligned input row pairs")
    padded_rows = (tokens + m0 - 1) // m0 * m0
    r0 = m0 // 2
    aiv_rows = r0

    post_row, even_row, odd_row = preload_post_row, buffered_even, buffered_odd

    @T.macro
    def emit_post_wave(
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
        if padded_rows == tokens:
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
                post_row(x_tile, residual_tile, out_even, post, comb, rms_history, wave, local_row)
                T.copy(out_even[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")
                local_row = pair * 2 + 1
                row = first_row + local_row
                if pair + 1 < aiv_rows // 2:
                    T.copy(x[row + 1, :], x_tile[0, :])
                    T.copy(residual[row + 1, :, :], residual_tile[0, :, :])
                post_row(x_odd, residual_odd, out_odd, post, comb, rms_history, wave, local_row)
                T.copy(out_odd[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")
        else:
            first_src = T.min(first_row, tokens - 2)
            T.copy(x[first_src, :], x_tile[0, :])
            T.copy(residual[first_src, :, :], residual_tile[0, :, :])
            for u in T.Serial(aiv_rows // 2):
                src = T.min(first_row + 2 * u, tokens - 2)
                T.copy(post_mix[src : src + 2, :], post[2 * u : 2 * u + 2, :])
                T.copy(comb_res_mix[src : src + 2, :, :], comb[2 * u : 2 * u + 2, :, :])
            for pair in T.Serial(aiv_rows // 2):
                local_row = pair * 2
                row = first_row + local_row
                T.copy(x[T.min(row, tokens - 2) + 1, :], x_odd[0, :])
                T.copy(residual[T.min(row, tokens - 2) + 1, :, :], residual_odd[0, :, :])
                post_row(x_tile, residual_tile, out_even, post, comb, rms_history, wave, local_row)
                T.copy(out_even[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")
                local_row = pair * 2 + 1
                row = first_row + local_row
                if pair + 1 < aiv_rows // 2:
                    T.copy(x[T.min(row + 1, tokens - 2), :], x_tile[0, :])
                    T.copy(residual[T.min(row + 1, tokens - 2), :, :], residual_tile[0, :, :])
                post_row(x_odd, residual_odd, out_odd, post, comb, rms_history, wave, local_row)
                T.copy(out_odd[0, :, :], new_residual[row, :, :], l2_cache_ctrl="NORMAL_LV")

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
        even_row(x2, h_in, gamma, pre, rms_norm_eps, aiv_rows - 2, even_state, work0, work1)
        T.copy(new_residual[first_row, :, :], x2[0, :, :])
        odd_row(residual_odd, h_in, gamma, pre, rms_norm_eps, aiv_rows - 1, even_state, work0, work1)
        T.copy(h_in, y[first_row + aiv_rows - 2 : first_row + aiv_rows, :])
        for pair in T.Serial(aiv_rows // 2 - 1):
            local_row = pair * 2
            row = first_row + local_row
            T.copy(new_residual[row + 1, :, :], residual_odd[0, :, :])
            even_row(x2, h_in, gamma, pre, rms_norm_eps, local_row, even_state, work0, work1)
            local_row = pair * 2 + 1
            row = first_row + local_row
            if pair + 1 < aiv_rows // 2 - 1:
                T.copy(new_residual[row + 1, :, :], x2[0, :, :])
            odd_row(residual_odd, h_in, gamma, pre, rms_norm_eps, local_row, even_state, work0, work1)
            T.copy(h_in, y[row - 1 : row + 1, :])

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
        with T.MixedKernel(padded_rows // m0, sids=2) as (core, sid):
            start0 = core * m0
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
            parts = T.alloc_shared((2, aiv_rows, PROJECTION_COLS), "float32")
            rms_history = T.alloc_shared((1, aiv_rows), "float32")
            even_state = T.alloc_shared((8,), "float32")
            pre = T.alloc_shared((2 * aiv_rows, HC_MULT), "float32")
            sink_values = T.alloc_shared((HC_MULT, 64), "float32")
            sink_output = T.alloc_shared((HC_MULT, 64), "float32")
            shift_indices = T.alloc_shared((3, 64), "uint32")
            scales = T.alloc_shared((3,), "float32")
            bases = T.alloc_shared((PROJECTION_ROWS,), "float32")
            a0 = T.alloc_l1((16, GEMM_K), "bfloat16")
            b0 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            a1 = T.alloc_l1((16, GEMM_K), "bfloat16")
            b1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            c0 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            c1 = T.alloc_l1((PROJECTION_COLS, GEMM_K), "bfloat16")
            accum = T.alloc_l0c((2, 16, PROJECTION_COLS), "float32")
            pinned = T.alloc_l1((PERSIST, PROJECTION_COLS, GEMM_K), "bfloat16")
            T.annotate_buffer_versions({a0: 1, b0: 1, a1: 1, b1: 1, c0: 1, c1: 1, pinned: 1})
            # C holds the first weight pair.
            weight(0, fn, c0)
            weight(1, fn, c1)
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

            weight(6, fn, b0)
            weight(5, fn, b1)
            T.copy(mix_scales, scales)
            T.copy(mix_bases, bases)
            T.copy(norm_weight, gamma)
            with T.SimtVF(threads=128):
                for lane in T.Parallel(64):
                    shift_indices[0, lane] = lane // 2 * 2 + (lane + 1) % 2
                    shift_indices[2, lane] = lane // 4 * 4 + 3 - lane % 4
                    shift_indices[1, lane] = lane // 4 * 4 + (lane + 2) % 4

            # Keep the final pair in UB while the Cube completes both partitions.
            first0 = start0 + sid * r0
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
            project(r0, start0, new_residual, fn, 0, parts, a0, b0, a1, b1, accum, pinned, c0, c1)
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

    return main
