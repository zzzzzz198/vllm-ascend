# SPDX-License-Identifier: Apache-2.0
# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
import tilelang.ascend.language as T

HIDDEN_SIZE = 4096

HC_MULT = 4

PROJECTION_ROWS = 24

PROJECTION_COLS = 32

REDUCTION_SIZE = HC_MULT * HIDDEN_SIZE

GEMM_M_TILE = 16

SPLIT_K_TILE = 512


def split_program(k_grid: int, m_tile: int, projection_dtype: str = "float32"):
    M_TILE = m_tile
    rows = T.dynamic("rows")
    padded_rows = T.ceildiv(rows, M_TILE) * M_TILE
    split_k = REDUCTION_SIZE // k_grid
    k_steps = split_k // (2 * SPLIT_K_TILE)

    @T.prim_func
    def main(
        x: T.Tensor((rows, HIDDEN_SIZE), "bfloat16"),
        residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        post_mix: T.Tensor((rows, HC_MULT), "float32"),
        comb_res_mix: T.Tensor((rows, HC_MULT, HC_MULT), "float32"),
        fn: T.Tensor((PROJECTION_COLS, REDUCTION_SIZE), projection_dtype),
        new_residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        partial_mm: T.Tensor((k_grid, padded_rows, PROJECTION_COLS), "float32"),
        partial_rms: T.Tensor((k_grid * 2, rows), "float32"),
    ):
        # Tiny batches split K across 16 blocks. Each vector subcore writes its own RMS plane.
        with T.MixedKernel(T.ceildiv(rows, M_TILE) * k_grid, sids=2) as (block, sid):
            m_index = block // k_grid
            k_index = block % k_grid
            row_start = m_index * M_TILE
            row_count = T.min(M_TILE, rows - row_start)

            x_tile = T.alloc_shared((M_TILE, SPLIT_K_TILE), "bfloat16")
            residual_tile = T.alloc_shared((M_TILE, HC_MULT, SPLIT_K_TILE), "bfloat16")
            post = T.alloc_shared((M_TILE, HC_MULT), "float32")
            comb = T.alloc_shared((M_TILE, HC_MULT, HC_MULT), "float32")
            x2 = T.alloc_shared((GEMM_M_TILE, SPLIT_K_TILE), "bfloat16")
            projection_tile = T.alloc_shared((GEMM_M_TILE, SPLIT_K_TILE), projection_dtype)
            rms_accum = T.alloc_shared((M_TILE,), "float32")
            a_l1 = T.alloc_l1((2, GEMM_M_TILE, SPLIT_K_TILE), projection_dtype)
            b_l1 = T.alloc_l1((2, PROJECTION_COLS, SPLIT_K_TILE), projection_dtype)
            accum = T.alloc_l0c((GEMM_M_TILE, PROJECTION_COLS), "float32")

            T.clear(rms_accum)
            T.copy(post_mix[row_start : row_start + row_count, :], post[:row_count, :])
            T.copy(comb_res_mix[row_start : row_start + row_count, :, :], comb[:row_count, :, :])

            for step in T.Serial(k_steps):
                k_start = k_index * split_k + (step * 2 + sid) * SPLIT_K_TILE
                head = k_start // HIDDEN_SIZE
                d_start = k_start % HIDDEN_SIZE
                T.copy(x[row_start : row_start + row_count, d_start : d_start + SPLIT_K_TILE], x_tile[:row_count, :])
                for input_head in T.Unroll(HC_MULT):
                    T.copy(
                        residual[row_start : row_start + row_count, input_head, d_start : d_start + SPLIT_K_TILE],
                        residual_tile[:row_count, input_head, :],
                    )
                for cube_sid in T.Unroll(2):
                    T.copy(
                        fn[
                            :,
                            k_index * split_k + (step * 2 + cube_sid) * SPLIT_K_TILE : k_index * split_k
                            + (step * 2 + cube_sid + 1) * SPLIT_K_TILE,
                        ],
                        b_l1[cube_sid, :, :],
                    )
                with T.SimdVF():
                    scalar_mask = T.simd.pset(32, "PAT_VL1")
                    for m in T.Serial(M_TILE):
                        if m < row_count:
                            post_reg = T.simd.alloc_local((1,), "float32")
                            comb_regs = T.simd.alloc_local((HC_MULT,), "float32")
                            post_reg[0] = T.simd.vld(post[m, head], dist="BRC_B32")
                            for input_head in T.Unroll(HC_MULT):
                                comb_regs[input_head] = T.simd.vld(comb[m, input_head, head], dist="BRC_B32")
                            square_acc = T.simd.alloc_local((1,), "float32")
                            square_acc[0] = T.simd.vdup(T.float32(0), "float32")
                            for vector in T.Serial(SPLIT_K_TILE // 64):
                                value = T.simd.alloc_local((1,), "float32")
                                value[0] = T.simd.vmul(
                                    T.simd.vcvt(T.simd.vld(x_tile[m, vector * 64], dist="UNPK_B16"), "float32"),
                                    post_reg[0],
                                )
                                for input_head in T.Unroll(HC_MULT):
                                    T.simd.vmula(
                                        value[0],
                                        T.simd.vcvt(
                                            T.simd.vld(residual_tile[m, input_head, vector * 64], dist="UNPK_B16"),
                                            "float32",
                                        ),
                                        comb_regs[input_head],
                                    )
                                rounded = T.simd.vcvt(value[0], "bfloat16")
                                square_input = value[0]
                                T.simd.vsts(x2[m, vector * 64], rounded, dist="PK_B32", extent=64)
                                if projection_dtype != "bfloat16":
                                    rounded_fp32 = T.simd.vcvt(rounded, "float32")
                                    T.simd.vsts(projection_tile[m, vector * 64], rounded_fp32, extent=64)
                                    square_input = rounded_fp32
                                T.simd.vmula(square_acc[0], square_input, square_input)
                            total = T.simd.vdupv(T.simd.vcadd(square_acc[0]))
                            previous = T.simd.vld(rms_accum[m], dist="BRC_B32")
                            T.simd.vsts(
                                rms_accum[m],
                                T.simd.vadd(total, previous),
                                scalar_mask,
                                dist="ONEPT_B32",
                                extent=1,
                            )
                T.copy(
                    x2[:row_count, :],
                    new_residual[row_start : row_start + row_count, head, d_start : d_start + SPLIT_K_TILE],
                )
                T.copy(x2 if projection_dtype == "bfloat16" else projection_tile, a_l1[sid, :, :])
                for cube_sid in T.Unroll(2):
                    T.gemm(
                        a_l1[cube_sid, :, :],
                        b_l1[cube_sid, :, :],
                        accum,
                        transpose_B=True,
                        clear_accum=(step == 0 and cube_sid == 0),
                    )

            with T.SimtVF(threads=128):
                for m in T.Parallel(M_TILE):
                    if m < row_count:
                        partial_rms[k_index * 2 + sid, row_start + m] = rms_accum[m]
            T.copy(
                accum[:row_count, :PROJECTION_ROWS],
                partial_mm[k_index, row_start : row_start + row_count, :PROJECTION_ROWS],
            )

    return main


K_TILE = 256


def row_program(
    k_grid: int,
    m_tile: int,
    projection_dtype: str = "float32",
    shared_accum: bool = False,
    late_store: bool = False,
):
    M_TILE = m_tile
    rows = T.dynamic("rows")
    padded_rows = T.ceildiv(rows, M_TILE) * M_TILE
    tile_cap = K_TILE if projection_dtype == "bfloat16" else K_TILE // 2
    k_tile = min(tile_cap, HIDDEN_SIZE // (k_grid * 2))
    d_per_sid = HIDDEN_SIZE // (k_grid * 2)
    d_steps = d_per_sid // k_tile
    gemm_k = HC_MULT * k_tile
    mm_parts = k_grid if shared_accum else k_grid * 2

    @T.prim_func
    def main(
        x: T.Tensor((rows, HIDDEN_SIZE), "bfloat16"),
        residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        post_mix: T.Tensor((rows, HC_MULT), "float32"),
        comb_res_mix: T.Tensor((rows, HC_MULT, HC_MULT), "float32"),
        fn: T.Tensor((PROJECTION_COLS, REDUCTION_SIZE), projection_dtype),
        new_residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        partial_mm: T.Tensor((mm_parts, padded_rows, PROJECTION_COLS), "float32"),
        partial_rms: T.Tensor((rows, k_grid * 2), "float32"),
    ):
        # Overlap residual updates with Cube reads. One K block keeps a third weight tile in L1.
        with T.MixedKernel(T.ceildiv(rows, M_TILE) * k_grid, sids=2) as (block, sid):
            m_index = block // k_grid
            k_index = block % k_grid
            row_start = m_index * M_TILE
            row_count = T.min(M_TILE, rows - row_start)

            x_tile = T.alloc_shared((M_TILE, k_tile), "bfloat16")
            residual_tile = T.alloc_shared((M_TILE, HC_MULT, k_tile), "bfloat16")
            post = T.alloc_shared((M_TILE, HC_MULT), "float32")
            comb = T.alloc_shared((M_TILE, HC_MULT, HC_MULT), "float32")
            projection_tile = (
                residual_tile
                if projection_dtype == "bfloat16"
                else T.alloc_shared((GEMM_M_TILE, HC_MULT, k_tile), projection_dtype)
            )
            rms_accum = T.alloc_shared((M_TILE,), "float32")
            a_l1 = T.alloc_l1((2, GEMM_M_TILE, gemm_k), projection_dtype)
            b_l1 = T.alloc_l1((2, PROJECTION_COLS, gemm_k), projection_dtype)
            accum = T.alloc_l0c((1 if shared_accum else 2, GEMM_M_TILE, PROJECTION_COLS), "float32")
            T.annotate_unlimit_memory("shared")
            T.annotate_buffer_versions({x_tile: 2, residual_tile: 3, a_l1: 2, b_l1: (3 if k_grid == 1 else 2)})

            T.clear(rms_accum)
            T.copy(post_mix[row_start : row_start + row_count, :], post[:row_count, :])
            T.copy(comb_res_mix[row_start : row_start + row_count, :, :], comb[:row_count, :, :])

            for step in T.Serial(d_steps):
                d_start = k_index * HIDDEN_SIZE // k_grid + sid * d_per_sid + step * k_tile
                T.copy(x[row_start : row_start + row_count, d_start : d_start + k_tile], x_tile[:row_count, :])
                for input_head in T.Unroll(HC_MULT):
                    T.copy(
                        residual[row_start : row_start + row_count, input_head, d_start : d_start + k_tile],
                        residual_tile[:row_count, input_head, :],
                    )
                for cube_sid in T.Unroll(2):
                    cube_d_start = k_index * HIDDEN_SIZE // k_grid + cube_sid * d_per_sid + step * k_tile
                    for output_head in T.Unroll(HC_MULT):
                        T.copy(
                            fn[
                                :,
                                output_head * HIDDEN_SIZE + cube_d_start : output_head * HIDDEN_SIZE
                                + cube_d_start
                                + k_tile,
                            ],
                            b_l1[cube_sid, :, output_head * k_tile : (output_head + 1) * k_tile],
                        )
                with T.SimdVF():
                    scalar_mask = T.simd.pset(32, "PAT_VL1")
                    fp32_mask = T.simd.pset(32, "PAT_ALL")
                    bf16_mask = T.simd.pset(16, "PAT_ALL")
                    for m in T.Serial(M_TILE):
                        if m < row_count:
                            post_regs = T.simd.alloc_local((HC_MULT,), "float32")
                            comb_regs = T.simd.alloc_local((HC_MULT * HC_MULT,), "float32")
                            for output_head in T.Unroll(HC_MULT):
                                post_regs[output_head] = T.simd.vld(post[m, output_head], dist="BRC_B32")
                            for input_head in T.Unroll(HC_MULT):
                                for output_head in T.Unroll(HC_MULT):
                                    comb_regs[input_head * HC_MULT + output_head] = T.simd.vld(
                                        comb[m, input_head, output_head], dist="BRC_B32"
                                    )
                            square_acc01 = T.simd.alloc_local((1,), "float32")
                            square_acc23 = T.simd.alloc_local((1,), "float32")
                            square_acc01[0] = T.simd.vdup(T.float32(0), "float32")
                            square_acc23[0] = T.simd.vdup(T.float32(0), "float32")
                            for vector in T.Serial(k_tile // 64):
                                values = T.simd.alloc_local((HC_MULT,), "float32")
                                x_value = T.simd.vcvt(
                                    T.simd.vld(x_tile[m, vector * 64], dist="UNPK_B16"),
                                    "float32",
                                    mask=bf16_mask,
                                )
                                for output_head in T.Unroll(HC_MULT):
                                    values[output_head] = T.simd.vmul(x_value, post_regs[output_head], mask=fp32_mask)
                                for input_head in T.Unroll(HC_MULT):
                                    source = T.simd.vcvt(
                                        T.simd.vld(residual_tile[m, input_head, vector * 64], dist="UNPK_B16"),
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
                                    square_input = values[output_head]
                                    T.simd.vsts(
                                        residual_tile[m, output_head, vector * 64], rounded, dist="PK_B32", extent=64
                                    )
                                    if projection_dtype != "bfloat16":
                                        rounded_fp32 = T.simd.vcvt(rounded, "float32", mask=bf16_mask)
                                        T.simd.vsts(
                                            projection_tile[m, output_head, vector * 64], rounded_fp32, extent=64
                                        )
                                        square_input = rounded_fp32
                                    if output_head < 2:
                                        T.simd.vmula(square_acc01[0], square_input, square_input, mask=fp32_mask)
                                    else:
                                        T.simd.vmula(square_acc23[0], square_input, square_input, mask=fp32_mask)
                            total = T.simd.vdupv(T.simd.vcadd(T.simd.vadd(square_acc01[0], square_acc23[0])))
                            previous = T.simd.vld(rms_accum[m], dist="BRC_B32")
                            T.simd.vsts(
                                rms_accum[m],
                                T.simd.vadd(total, previous),
                                scalar_mask,
                                dist="ONEPT_B32",
                                extent=1,
                            )
                if not late_store:
                    for output_head in T.Unroll(HC_MULT):
                        T.copy(
                            residual_tile[:row_count, output_head, :],
                            new_residual[row_start : row_start + row_count, output_head, d_start : d_start + k_tile],
                            l2_cache_ctrl="NORMAL_LV",
                        )
                T.copy(residual_tile if projection_dtype == "bfloat16" else projection_tile, a_l1[sid, :, :])
                for cube_sid in T.Unroll(2):
                    T.gemm(
                        a_l1[cube_sid, :, :],
                        b_l1[cube_sid, :, :],
                        accum[0 if shared_accum else cube_sid, :, :],
                        transpose_B=True,
                        clear_accum=(step == 0 and (not shared_accum or cube_sid == 0)),
                    )
                if late_store:
                    for output_head in T.Unroll(HC_MULT):
                        T.copy(
                            residual_tile[:row_count, output_head, :],
                            new_residual[row_start : row_start + row_count, output_head, d_start : d_start + k_tile],
                            l2_cache_ctrl="NORMAL_LV",
                        )

            with T.SimtVF(threads=128):
                for m in T.Parallel(M_TILE):
                    if m < row_count:
                        partial_rms[row_start + m, k_index * 2 + sid] = rms_accum[m]
            if shared_accum:
                T.copy(
                    accum[0, :row_count, :PROJECTION_ROWS],
                    partial_mm[k_index, row_start : row_start + row_count, :PROJECTION_ROWS],
                )
            else:
                for cube_sid in T.Unroll(2):
                    T.copy(
                        accum[cube_sid, :row_count, :PROJECTION_ROWS],
                        partial_mm[k_index * 2 + cube_sid, row_start : row_start + row_count, :PROJECTION_ROWS],
                    )

    return main


def packed_program(
    k_grid: int,
    m_tile: int,
    projection_dtype: str = "float32",
    shared_accum: bool = False,
    late_store: bool = False,
):
    M_TILE = m_tile
    rows = T.dynamic("rows")
    padded_rows = T.ceildiv(rows, M_TILE) * M_TILE
    tile_cap = K_TILE if projection_dtype == "bfloat16" else K_TILE // 2
    k_tile = min(tile_cap, HIDDEN_SIZE // (k_grid * 2))
    d_per_sid = HIDDEN_SIZE // (k_grid * 2)
    d_steps = d_per_sid // k_tile
    gemm_k = HC_MULT * k_tile
    mm_parts = k_grid if shared_accum else k_grid * 2

    @T.prim_func
    def main(
        x: T.Tensor((rows, HIDDEN_SIZE), "bfloat16"),
        residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        post_mix: T.Tensor((rows, HC_MULT), "float32"),
        comb_res_mix: T.Tensor((rows, HC_MULT, HC_MULT), "float32"),
        fn: T.Tensor((HIDDEN_SIZE // K_TILE, PROJECTION_COLS, HC_MULT * K_TILE), projection_dtype),
        new_residual: T.Tensor((rows, HC_MULT, HIDDEN_SIZE), "bfloat16"),
        partial_mm: T.Tensor((mm_parts, padded_rows, PROJECTION_COLS), "float32"),
        partial_rms: T.Tensor((rows, k_grid * 2), "float32"),
    ):
        # Packing groups four stream slices into one contiguous weight tile for each Cube transfer.
        with T.MixedKernel(T.ceildiv(rows, M_TILE) * k_grid, sids=2) as (block, sid):
            m_index = block // k_grid
            k_index = block % k_grid
            row_start = m_index * M_TILE
            row_count = T.min(M_TILE, rows - row_start)

            x_tile = T.alloc_shared((M_TILE, k_tile), "bfloat16")
            residual_tile = T.alloc_shared((M_TILE, HC_MULT, k_tile), "bfloat16")
            post = T.alloc_shared((M_TILE, HC_MULT), "float32")
            comb = T.alloc_shared((M_TILE, HC_MULT, HC_MULT), "float32")
            projection_tile = (
                residual_tile
                if projection_dtype == "bfloat16"
                else T.alloc_shared((GEMM_M_TILE, HC_MULT, k_tile), projection_dtype)
            )
            rms_accum = T.alloc_shared((M_TILE,), "float32")
            a_l1 = T.alloc_l1((2, GEMM_M_TILE, gemm_k), projection_dtype)
            b_l1 = T.alloc_l1((4, PROJECTION_COLS, gemm_k), projection_dtype)
            accum = T.alloc_l0c((1 if shared_accum else 2, GEMM_M_TILE, PROJECTION_COLS), "float32")
            T.annotate_unlimit_memory("shared")
            T.annotate_buffer_versions({x_tile: 2, residual_tile: 3, a_l1: 2})

            T.clear(rms_accum)
            T.copy(post_mix[row_start : row_start + row_count, :], post[:row_count, :])
            T.copy(comb_res_mix[row_start : row_start + row_count, :, :], comb[:row_count, :, :])

            for step in T.Serial(d_steps):
                d_start = k_index * HIDDEN_SIZE // k_grid + sid * d_per_sid + step * k_tile
                T.copy(x[row_start : row_start + row_count, d_start : d_start + k_tile], x_tile[:row_count, :])
                for input_head in T.Unroll(HC_MULT):
                    T.copy(
                        residual[row_start : row_start + row_count, input_head, d_start : d_start + k_tile],
                        residual_tile[:row_count, input_head, :],
                    )
                for cube_sid in T.Unroll(2):
                    cube_d_start = k_index * HIDDEN_SIZE // k_grid + cube_sid * d_per_sid + step * k_tile
                    T.copy(
                        fn[cube_d_start // k_tile, :, :],
                        b_l1[(step % 2) * 2 + cube_sid, :, :],
                    )
                with T.SimdVF():
                    scalar_mask = T.simd.pset(32, "PAT_VL1")
                    fp32_mask = T.simd.pset(32, "PAT_ALL")
                    bf16_mask = T.simd.pset(16, "PAT_ALL")
                    for m in T.Serial(M_TILE):
                        if m < row_count:
                            post_regs = T.simd.alloc_local((HC_MULT,), "float32")
                            comb_regs = T.simd.alloc_local((HC_MULT * HC_MULT,), "float32")
                            for output_head in T.Unroll(HC_MULT):
                                post_regs[output_head] = T.simd.vld(post[m, output_head], dist="BRC_B32")
                            for input_head in T.Unroll(HC_MULT):
                                for output_head in T.Unroll(HC_MULT):
                                    comb_regs[input_head * HC_MULT + output_head] = T.simd.vld(
                                        comb[m, input_head, output_head], dist="BRC_B32"
                                    )
                            square_acc01 = T.simd.alloc_local((1,), "float32")
                            square_acc23 = T.simd.alloc_local((1,), "float32")
                            square_acc01[0] = T.simd.vdup(T.float32(0), "float32")
                            square_acc23[0] = T.simd.vdup(T.float32(0), "float32")
                            for vector in T.Serial(k_tile // 64):
                                values = T.simd.alloc_local((HC_MULT,), "float32")
                                x_value = T.simd.vcvt(
                                    T.simd.vld(x_tile[m, vector * 64], dist="UNPK_B16"),
                                    "float32",
                                    mask=bf16_mask,
                                )
                                for output_head in T.Unroll(HC_MULT):
                                    values[output_head] = T.simd.vmul(x_value, post_regs[output_head], mask=fp32_mask)
                                for input_head in T.Unroll(HC_MULT):
                                    source = T.simd.vcvt(
                                        T.simd.vld(residual_tile[m, input_head, vector * 64], dist="UNPK_B16"),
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
                                    square_input = values[output_head]
                                    T.simd.vsts(
                                        residual_tile[m, output_head, vector * 64], rounded, dist="PK_B32", extent=64
                                    )
                                    if projection_dtype != "bfloat16":
                                        rounded_fp32 = T.simd.vcvt(rounded, "float32", mask=bf16_mask)
                                        T.simd.vsts(
                                            projection_tile[m, output_head, vector * 64], rounded_fp32, extent=64
                                        )
                                        square_input = rounded_fp32
                                    if output_head < 2:
                                        T.simd.vmula(square_acc01[0], square_input, square_input, mask=fp32_mask)
                                    else:
                                        T.simd.vmula(square_acc23[0], square_input, square_input, mask=fp32_mask)
                            total = T.simd.vdupv(T.simd.vcadd(T.simd.vadd(square_acc01[0], square_acc23[0])))
                            previous = T.simd.vld(rms_accum[m], dist="BRC_B32")
                            T.simd.vsts(
                                rms_accum[m],
                                T.simd.vadd(total, previous),
                                scalar_mask,
                                dist="ONEPT_B32",
                                extent=1,
                            )
                if not late_store:
                    for output_head in T.Unroll(HC_MULT):
                        T.copy(
                            residual_tile[:row_count, output_head, :],
                            new_residual[row_start : row_start + row_count, output_head, d_start : d_start + k_tile],
                            l2_cache_ctrl="NORMAL_LV",
                        )
                T.copy(residual_tile if projection_dtype == "bfloat16" else projection_tile, a_l1[sid, :, :])
                for cube_sid in T.Unroll(2):
                    T.gemm(
                        a_l1[cube_sid, :, :],
                        b_l1[(step % 2) * 2 + cube_sid, :, :],
                        accum[0 if shared_accum else cube_sid, :, :],
                        transpose_B=True,
                        clear_accum=(step == 0 and (not shared_accum or cube_sid == 0)),
                    )
                if late_store:
                    for output_head in T.Unroll(HC_MULT):
                        T.copy(
                            residual_tile[:row_count, output_head, :],
                            new_residual[row_start : row_start + row_count, output_head, d_start : d_start + k_tile],
                            l2_cache_ctrl="NORMAL_LV",
                        )

            with T.SimtVF(threads=128):
                for m in T.Parallel(M_TILE):
                    if m < row_count:
                        partial_rms[row_start + m, k_index * 2 + sid] = rms_accum[m]
            if shared_accum:
                T.copy(
                    accum[0, :row_count, :PROJECTION_ROWS],
                    partial_mm[k_index, row_start : row_start + row_count, :PROJECTION_ROWS],
                )
            else:
                for cube_sid in T.Unroll(2):
                    T.copy(
                        accum[cube_sid, :row_count, :PROJECTION_ROWS],
                        partial_mm[k_index * 2 + cube_sid, row_start : row_start + row_count, :PROJECTION_ROWS],
                    )

    return main
