/**************************************************************************/
/* gemm.hpp                                                               */
/**************************************************************************/
/*                          This file is part of:                         */
/*                                SushiBLAS                               */
/*                https://github.com/SushiSystems/SushiBLAS               */
/*                         https://sushisystems.io                        */
/**************************************************************************/
/* Copyright (c) 2026-present Mustafa Garip & Sushi Systems               */
/*                                                                        */
/* Licensed under the Apache License, Version 2.0 (the "License"); you    */
/* may not use this file except in compliance with the License. You may   */
/* obtain a copy of the License at                                        */
/*                                                                        */
/*     https://www.apache.org/licenses/LICENSE-2.0                        */
/*                                                                        */
/* Unless required by applicable law or agreed to in writing, software    */
/* distributed under the License is distributed on an "AS IS" BASIS,      */
/* WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or        */
/* implied. See the License for the specific language governing           */
/* permissions and limitations under the License.                         */
/*                                                                        */
/* Tiling ported from portBLAS, Copyright (C) Codeplay Software Limited   */
/* Apache-2.0, see NOTICE.md                                              */
/**************************************************************************/

/**
 * @file gemm.hpp
 * @brief Declares the SYCL GEMM kernels and the tile geometry they launch with.
 * @author Mustafa Garip
 */

#pragma once

#include <mutex>
#include <complex>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>

#include <SushiBLAS/blas_seam_kernels/blas_seam_kernels_log_category.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_log.hpp>
#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Returns one operand element, or zero for coordinates outside the matrix.
                 * @tparam Access Brick with `T at(const T*, int64_t, int64_t) const`, such as
                 *         OperandAccess or SymmetricAccess.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Access>
                [[nodiscard]] inline T load_operand(const T* p, int64_t row, int64_t col,
                                                    int64_t rows, int64_t cols,
                                                    const Access& s) noexcept
                {
                    if (row >= rows || col >= cols)
                        return T(0);
                    return s.at(p, row, col);
                }

                /// @brief Returns whether neighbouring columns of op(X) are neighbouring elements.
                [[nodiscard]] inline constexpr bool has_contiguous_rows(
                    const OperandAccess& access) noexcept
                {
                    return access.col == 1;
                }

                /// @brief Returns false: a row read through another brick is not known contiguous.
                template<typename Access>
                [[nodiscard]] inline constexpr bool has_contiguous_rows(const Access&) noexcept
                {
                    return false;
                }

                /// @brief Returns whether neighbouring rows of op(X) are neighbouring elements.
                [[nodiscard]] inline constexpr bool has_contiguous_columns(
                    const OperandAccess& access) noexcept
                {
                    return access.row == 1;
                }

                /// @brief Returns false: a column read through another brick is not known contiguous.
                template<typename Access>
                [[nodiscard]] inline constexpr bool has_contiguous_columns(const Access&) noexcept
                {
                    return false;
                }

                /**
                 * @brief Returns element (row0 + r, col0 + c) of an inside block through at().
                 * @pre The whole block lies inside the matrix.
                 */
                template<typename T, typename Access>
                [[nodiscard]] inline T load_interior(const T* p, int64_t row0, int64_t col0, int r,
                                                     int c, const Access& s, bool) noexcept
                {
                    return s.at(p, row0 + r, col0 + c);
                }

                /**
                 * @brief Returns element (row0 + r, col0 + c) of a block inside the matrix.
                 * @param narrow Every offset inside the block fits in 32 bits, which then carry it.
                 * @pre The whole block lies inside the matrix.
                 */
                template<typename T>
                [[nodiscard]] inline T load_interior(const T* p, int64_t row0, int64_t col0, int r,
                                                     int c, const OperandAccess& s,
                                                     bool narrow) noexcept
                {
                    const T* origin = p + s.index(row0, col0);
                    if (!narrow)
                        return conjugate_if(s.conjugated, origin[s.index(r, c)]);
                    return conjugate_if(s.conjugated,
                                        origin[Indexing::narrow_offset(r, c, s.row, s.col)]);
                }

                /// @brief Returns whether every offset inside a rows x cols block fits in 32 bits.
                [[nodiscard]] inline constexpr bool block_fits_int32(const OperandAccess& s,
                                                                     int rows, int cols) noexcept
                {
                    return Indexing::block_fits_int32(s.row, s.col, rows, cols);
                }

                /// @brief Holds the lanes of one 128-bit load of T; 1 marks a type read by element.
                template<typename T>
                struct StagedLanes
                {
                    /** @brief Elements one load reads. */
                    static constexpr int K_VALUE = GemmVectorLanes<T>::K_VALUE;
                };

                /**
                 * @brief Returns whether whole tiles of an operand can be staged by 128-bit loads.
                 * @param stride_batch Elements between the operands of two batch entries.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] inline bool stages_by_vector(const T* p, const OperandAccess& s,
                                                           int64_t stride_batch) noexcept
                {
                    constexpr int64_t K_LANES = StagedLanes<T>::K_VALUE;
                    constexpr std::uintptr_t K_LOAD_BYTES = 16;
                    if (K_LANES == 1 || s.conjugated)
                        return false;

                    const int64_t lead = Indexing::lead_stride(s.row, s.col);
                    return Indexing::strides_are_aligned(lead, K_LANES, stride_batch, K_LANES) &&
                           reinterpret_cast<std::uintptr_t>(p) % K_LOAD_BYTES == 0;
                }

                /// @brief Returns false: a brick other than OperandAccess is staged by element.
                template<typename T, typename Access>
                [[nodiscard]] inline bool stages_by_vector(const T*, const Access&,
                                                           int64_t) noexcept
                {
                    return false;
                }

                /**
                 * @brief Returns the StagedLanes<T> elements that start at p, in one load.
                 * @pre p is 16-byte aligned and points into global memory.
                 */
                template<typename T>
                [[nodiscard]] inline sycl::vec<T, StagedLanes<T>::K_VALUE> load_lanes(
                    const T* p) noexcept
                {
                    using sycl::access::address_space;
                    sycl::vec<T, StagedLanes<T>::K_VALUE> lanes;
                    lanes.load(0, sycl::address_space_cast<address_space::global_space,
                                                           sycl::access::decorated::no>(p));
                    return lanes;
                }

                /// @brief Returns false: a brick other than OperandAccess has no offsets to narrow.
                template<typename Access>
                [[nodiscard]] inline constexpr bool block_fits_int32(const Access&, int,
                                                                     int) noexcept
                {
                    return false;
                }

                /**
                 * @brief Holds how stage_block reads one operand, decided on the host.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                struct StagePlan
                {
                    bool columns_contiguous = false; /**< Neighbouring rows are adjacent. */
                    bool narrow = false;             /**< Offsets inside a block fit 32 bits. */
                    bool vector = false;             /**< Whole blocks take 128-bit loads. */
                };

                /// @brief Returns the StagePlan of an operand staged in Rows x Cols blocks.
                template<int Rows, int Cols, typename T, typename Access>
                [[nodiscard]] inline StagePlan stage_plan(const T* p, const Access& s,
                                                          int64_t stride_batch) noexcept
                {
                    return StagePlan{has_contiguous_columns(s), block_fits_int32(s, Rows, Cols),
                                     stages_by_vector(p, s, stride_batch)};
                }

                /**
                 * @brief Reads and writes the elements of a local tile whose rows are split into
                 *        fragments of F neighbouring elements, read by one load each.
                 * @tparam F A power of two; 1 stores plain elements.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, int F>
                struct LocalFragment
                {
                    /** @brief The element type of the local accessor that holds the tile. */
                    using Element = std::conditional_t<(F > 1), sycl::vec<T, F>, T>;

                    /** @brief Writes value at element offset of the tile. */
                    template<typename Tile>
                    static void store(const Tile& tile, int offset, T value) noexcept
                    {
                        if constexpr (F > 1)
                            tile[offset / F][offset % F] = value;
                        else
                            tile[offset] = value;
                    }

                    /**
                     * @brief Copies the F elements at element offset of the tile into out.
                     * @pre offset is a multiple of F.
                     */
                    template<typename Tile>
                    static void load(const Tile& tile, int offset, T* out) noexcept
                    {
                        if constexpr (F > 1)
                        {
                            const Element lanes = tile[offset / F];
                            for (int l = 0; l < F; ++l)
                                out[l] = lanes[l];
                        }
                        else
                        {
                            out[0] = tile[offset];
                        }
                    }
                };

                /**
                 * @brief Writes element (r, c) of a staged block into a local tile of leading
                 *        dimension Ld, row by row, or column by column when Transposed.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, int F, int Ld, bool Transposed, typename Tile>
                struct TileWriter
                {
                    /** @brief The local tile written. */
                    Tile tile;

                    /** @brief Writes value as element (r, c) of the staged block. */
                    void operator()(int r, int c, T value) const noexcept
                    {
                        const int offset = Transposed
                            ? static_cast<int>(Indexing::row_major_offset(c, Ld, r))
                            : static_cast<int>(Indexing::row_major_offset(r, Ld, c));
                        LocalFragment<T, F>::store(tile, offset, value);
                    }
                };

                /**
                 * @brief Stages the Rows x Cols block of op(X) at (row0, col0) into a local tile.
                 * @param write Writes element (r, c) of the block into the tile.
                 * @param linear The work-item's linear id in a group of Items work-items.
                 * @param rows The extent of op(X) down its rows, as cols is across its columns.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<int Rows, int Cols, int Items, typename T, typename Access,
                         typename Writer>
                inline void stage_block(const Writer& write, int linear, const T* p, int64_t row0,
                                        int64_t col0, int64_t rows, int64_t cols,
                                        const Access& s, const StagePlan& plan) noexcept
                {
                    // Whether the block is whole is the same for every work-item of the group.
                    const bool full = Indexing::block_is_whole(row0, col0, Rows, Cols, rows, cols);

                    if constexpr (StagedLanes<T>::K_VALUE > 1 &&
                                  std::is_same<Access, OperandAccess>::value)
                    {
                        constexpr int K_LANES = StagedLanes<T>::K_VALUE;
                        static_assert(Rows % K_LANES == 0 && Cols % K_LANES == 0,
                                      "a staged block must split into whole 128-bit loads");
                        if (full && plan.vector)
                        {
                            // One load takes K_LANES rows of a column, or K_LANES columns of a row.
                            for (int v = linear; v < Rows * Cols / K_LANES; v += Items)
                            {
                                const Indexing::GridCoord at = Indexing::stage_vector_coord(
                                    v, Rows, Cols, K_LANES, plan.columns_contiguous);
                                const int r = static_cast<int>(at.row);
                                const int c = static_cast<int>(at.col);
                                const auto lanes = load_lanes(p + s.index(row0 + r, col0 + c));
                                for (int l = 0; l < K_LANES; ++l)
                                {
                                    if (plan.columns_contiguous)
                                        write(r + l, c, lanes[l]);
                                    else
                                        write(r, c + l, lanes[l]);
                                }
                            }
                            return;
                        }
                    }

                    for (int idx = linear; idx < Rows * Cols; idx += Items)
                    {
                        const Indexing::GridCoord at =
                            Indexing::stage_coord(idx, Rows, Cols, plan.columns_contiguous);
                        const int r = static_cast<int>(at.row);
                        const int c = static_cast<int>(at.col);
                        write(r, c,
                              full ? load_interior(p, row0, col0, r, c, s, plan.narrow)
                                   : load_operand(p, row0 + r, col0 + c, rows, cols, s));
                    }
                }

                /**
                 * @brief Holds the accumulator byte budget per work-item of the LOCAL_TILED variant.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                inline constexpr std::size_t K_LOCAL_ACC_BYTES = 256;

                /**
                 * @brief Holds the accumulator byte budget per work-item of the NO_LOCAL variant.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                inline constexpr std::size_t K_NO_LOCAL_ACC_BYTES = 64;

                /**
                 * @brief Holds the compile-time geometry of the NO_LOCAL variant for element type T.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                struct GemmNoLocalTile
                {
                    /** @brief Rows of C accumulated privately by one work-item. */
                    static constexpr int K_ITEM_ROWS = register_block_dim<Accumulator<T>>(K_NO_LOCAL_ACC_BYTES, 4);

                    /** @brief Columns of C accumulated privately by one work-item. */
                    static constexpr int K_ITEM_COLS = K_ITEM_ROWS;
                };

                /**
                 * @brief Holds the compile-time geometry of the DEPTH_SPLIT variant for element type T.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                struct GemmDepthSplitTile
                {
                    /** @brief Rows of C accumulated privately by one work-item. */
                    static constexpr int K_ITEM_ROWS = register_block_dim<Accumulator<T>>(K_NO_LOCAL_ACC_BYTES, 4);

                    /** @brief Columns of C accumulated privately by one work-item. */
                    static constexpr int K_ITEM_COLS = K_ITEM_ROWS;

                    /** @brief Elements of C one work-group produces. */
                    static constexpr int K_BLOCK_ITEMS = K_ITEM_ROWS * K_ITEM_COLS;

                    /** @brief Most work-items of a group that sit side by side along a row of op(B). */
                    static constexpr std::size_t K_MAX_COLUMN_LANES = 16;

                    /** @brief K-steps every work-item of a group must have before the variant is chosen. */
                    static constexpr int K_MIN_ITEM_DEPTH = 16;

                    /**
                     * @brief Returns the local memory one work-group of width work-items needs, in bytes.
                     * @see modules/kernels/blas_seam_kernels/README.md
                     */
                    [[nodiscard]] static constexpr std::size_t local_mem_bytes(std::size_t width) noexcept
                    {
                        return width * static_cast<std::size_t>(K_BLOCK_ITEMS) * sizeof(Accumulator<T>);
                    }
                };

                /**
                 * @brief Holds how a tiled launch cuts K into slices, each summed into its own C.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                struct DepthSlices
                {
                    /** @brief Slices per batch entry; 1 sums the whole K into C. */
                    int64_t count = 1;

                    /** @brief K-steps per slice, a multiple of the K tile; 0 with one slice. */
                    int64_t depth = 0;

                    /** @brief Elements between the C of two neighbouring slices. */
                    int64_t c_stride = 0;
                };

                /**
                 * @brief Computes GEMM by tiling A and B through local memory, for devices with real scratchpad memory.
                 * @tparam Shape A GemmTileShape of T; every geometry constant comes from it.
                 * @pre The local allocation fits the device; gemm checks this before it calls.
                 * @param c Must not overlap A or B; read only when beta is not exactly zero.
                 * @param slices Cuts of whole K tiles; slice s of entry i writes c + i*str_c + s*c_stride.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape = GemmTile<T, GemmTileRole::Balanced>,
                         typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] sycl::event gemm_local_tiled(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue, DepthSlices slices = DepthSlices{})
                {
                    using W = Accumulator<T>;
                    using Configuration = Shape;
                    constexpr int K_FRAGMENT = Configuration::K_FRAGMENT;
                    using Fragment = LocalFragment<T, K_FRAGMENT>;
                    using Element = typename Fragment::Element;

                    SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY, Device::hosts_local_tile(
                                  Device::profile_for(queue),
                                  {Configuration::local_mem_bytes(),
                                   static_cast<std::size_t>(Configuration::K_WG_ITEMS)}),
                              "gemm_local_tiled launched on a device that cannot host its local tile");

                    const int64_t m_groups = Indexing::group_count(m, Configuration::K_BLOCK_M);
                    const int64_t n_groups = Indexing::group_count(n, Configuration::K_BLOCK_N);

                    SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY,
                              slices.count == 1 || slices.depth % Configuration::K_TILE_K == 0,
                              "a depth slice must hold whole K tiles");

                    const sycl::range<3> global(
                        static_cast<std::size_t>(batch_size * slices.count),
                        static_cast<std::size_t>(m_groups * Configuration::K_WG_ROWS),
                        static_cast<std::size_t>(n_groups * Configuration::K_WG_COLS));
                    const sycl::range<3> local(
                        1, static_cast<std::size_t>(Configuration::K_WG_ROWS),
                        static_cast<std::size_t>(Configuration::K_WG_COLS));

                    // Each operand is staged along the axis its elements are adjacent on.
                    const StagePlan a_plan =
                        stage_plan<Configuration::K_BLOCK_M, Configuration::K_TILE_K>(
                            a, a_access, str_a);
                    const StagePlan b_plan =
                        stage_plan<Configuration::K_TILE_K, Configuration::K_BLOCK_N>(
                            b, b_access, str_b);

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);

                        // The A tile holds one row per K-step, so a fragment of rows is one load.
                        sycl::local_accessor<Element, 1> tile_a(
                            sycl::range<1>(static_cast<std::size_t>(Configuration::K_TILE_K) *
                                           Configuration::K_TILE_A_LD / K_FRAGMENT),
                            h);
                        sycl::local_accessor<Element, 1> tile_b(
                            sycl::range<1>(static_cast<std::size_t>(Configuration::K_TILE_K) *
                                           Configuration::K_TILE_B_LD / K_FRAGMENT),
                            h);

                        h.parallel_for(sycl::nd_range<3>(global, local), [=](sycl::nd_item<3> item)
                        {
                            // Only global offsets and strides are 64-bit; see modules/kernels/blas_seam_kernels/README.md.
                            const Indexing::SliceGroup owner = Indexing::slice_group(
                                static_cast<int64_t>(item.get_group(0)), slices.count);
                            const int64_t batch_id = owner.batch;
                            const Indexing::DepthRange depth =
                                Indexing::slice_depth_range(owner.slice, slices.depth, k);
                            const int64_t row0 = Indexing::block_origin(
                                static_cast<int64_t>(item.get_group(1)), Configuration::K_BLOCK_M, 0);
                            const int64_t col0 = Indexing::block_origin(
                                static_cast<int64_t>(item.get_group(2)), Configuration::K_BLOCK_N, 0);
                            const int local_row = static_cast<int>(item.get_local_id(1));
                            const int local_col = static_cast<int>(item.get_local_id(2));
                            const int local_linear = static_cast<int>(Indexing::row_major_offset(
                                local_row, Configuration::K_WG_COLS, local_col));

                            const T* A = a + batch_id * str_a;
                            const T* B = b + batch_id * str_b;

                            // Only C is __restrict__: a and b may alias; see modules/kernels/blas_seam_kernels/README.md.
                            T* __restrict__ C =
                                c + batch_id * str_c + owner.slice * slices.c_stride;

                            const TileWriter<T, K_FRAGMENT, Configuration::K_TILE_A_LD, true,
                                             decltype(tile_a)>
                                write_a{tile_a};
                            const TileWriter<T, K_FRAGMENT, Configuration::K_TILE_B_LD, false,
                                             decltype(tile_b)>
                                write_b{tile_b};

                            W acc[Configuration::K_ITEM_ROWS][Configuration::K_ITEM_COLS];
                            #pragma unroll
                            for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                #pragma unroll
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                    acc[ii][jj] = W(0);

                            // One local buffer and two barriers per K-step; see modules/kernels/blas_seam_kernels/README.md.
                            for (int64_t k0 = depth.begin; k0 < depth.end;
                                 k0 += Configuration::K_TILE_K)
                            {
                                // The whole group stages block_m x tile_k of A and tile_k x block_n of B; see modules/kernels/blas_seam_kernels/README.md.
                                stage_block<Configuration::K_BLOCK_M, Configuration::K_TILE_K,
                                            Configuration::K_WG_ITEMS>(
                                    write_a, local_linear, A, row0, k0, m, k, a_access, a_plan);
                                stage_block<Configuration::K_TILE_K, Configuration::K_BLOCK_N,
                                            Configuration::K_WG_ITEMS>(
                                    write_b, local_linear, B, k0, col0, k, n, b_access, b_plan);

                                sycl::group_barrier(item.get_group());

                                // Staged out-of-range elements are zero, so the full tile_k width sums exactly; see modules/kernels/blas_seam_kernels/README.md.
                                #pragma unroll
                                for (int kk = 0; kk < Configuration::K_TILE_K; ++kk)
                                {
                                    // Each work-item reads its rows and columns as whole fragments; see modules/kernels/blas_seam_kernels/README.md.
                                    T reg_a[Configuration::K_ITEM_ROWS];
                                    T reg_b[Configuration::K_ITEM_COLS];

                                    #pragma unroll
                                    for (int ii = 0; ii < Configuration::K_ITEM_ROWS;
                                         ii += K_FRAGMENT)
                                        Fragment::load(
                                            tile_a,
                                            static_cast<int>(Indexing::row_major_offset(
                                                kk, Configuration::K_TILE_A_LD,
                                                Indexing::fragment_coord(
                                                    local_row, ii, K_FRAGMENT,
                                                    Configuration::K_WG_ROWS))),
                                            reg_a + ii);
                                    #pragma unroll
                                    for (int jj = 0; jj < Configuration::K_ITEM_COLS;
                                         jj += K_FRAGMENT)
                                        Fragment::load(
                                            tile_b,
                                            static_cast<int>(Indexing::row_major_offset(
                                                kk, Configuration::K_TILE_B_LD,
                                                Indexing::fragment_coord(
                                                    local_col, jj, K_FRAGMENT,
                                                    Configuration::K_WG_COLS))),
                                            reg_b + jj);

                                    #pragma unroll
                                    for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                        #pragma unroll
                                        for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                            acc[ii][jj] =
                                                Kernels::Detail::multiply_add(W(reg_a[ii]), W(reg_b[jj]), acc[ii][jj]);
                                }

                                sycl::group_barrier(item.get_group());
                            }

                            #pragma unroll
                            for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                            {
                                const int64_t global_row = row0 + Indexing::fragment_coord(
                                    local_row, ii, K_FRAGMENT, Configuration::K_WG_ROWS);
                                if (global_row >= m)
                                    continue;

                                #pragma unroll
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                {
                                    const int64_t global_col = col0 + Indexing::fragment_coord(
                                        local_col, jj, K_FRAGMENT, Configuration::K_WG_COLS);
                                    if (global_col >= n)
                                        continue;

                                    const int64_t c_idx = c_access.index(global_row, global_col);

                                    // beta == 0 must not read the prior C value, which may be uninitialised; see modules/kernels/blas_seam_kernels/README.md.
                                    const T value = (beta == T(0))
                                        ? T(multiply(W(alpha), acc[ii][jj]))
                                        : T(multiply(W(alpha), acc[ii][jj]) +
                                            multiply(W(beta), W(C[c_idx])));

                                    C[c_idx] = epilogue(value, global_row, global_col);
                                }
                            }
                        });
                    });
                }

                /**
                 * @brief Computes GEMM without local memory or barriers, reading operands from global memory.
                 * @param beta Exactly zero skips reading C.
                 * @param c Must not overlap A or B.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] sycl::event gemm_no_local(
                    sycl::queue& queue, const Device::Profile& profile,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue)
                {
                    using W = Accumulator<T>;
                    using Configuration = GemmNoLocalTile<T>;

                    const Indexing::GroupShape group =
                        Indexing::group_shape(Device::work_group_size(profile));
                    const int wg_rows = static_cast<int>(group.rows);
                    const int wg_cols = static_cast<int>(group.cols);

                    const int64_t block_m =
                        static_cast<int64_t>(wg_rows) * Configuration::K_ITEM_ROWS;
                    const int64_t block_n =
                        static_cast<int64_t>(wg_cols) * Configuration::K_ITEM_COLS;

                    const int64_t m_groups = Indexing::group_count(m, block_m);
                    const int64_t n_groups = Indexing::group_count(n, block_n);

                    const sycl::range<3> global(static_cast<std::size_t>(batch_size),
                                                static_cast<std::size_t>(m_groups) * group.rows,
                                                static_cast<std::size_t>(n_groups) * group.cols);
                    const sycl::range<3> local(1, group.rows, group.cols);

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);

                        h.parallel_for(sycl::nd_range<3>(global, local), [=](sycl::nd_item<3> item)
                        {
                            const int64_t batch_id = static_cast<int64_t>(item.get_group(0));

                            // Rows and columns form a strided lattice; see modules/kernels/blas_seam_kernels/README.md.
                            const int64_t row0 = Indexing::block_origin(
                                static_cast<int64_t>(item.get_group(1)), block_m,
                                static_cast<int64_t>(item.get_local_id(1)));
                            const int64_t col0 = Indexing::block_origin(
                                static_cast<int64_t>(item.get_group(2)), block_n,
                                static_cast<int64_t>(item.get_local_id(2)));

                            const T* A = a + batch_id * str_a;
                            const T* B = b + batch_id * str_b;

                            // Only C is __restrict__, because a and b may alias each other; see modules/kernels/blas_seam_kernels/README.md.
                            T* __restrict__ C = c + batch_id * str_c;

                            W acc[Configuration::K_ITEM_ROWS][Configuration::K_ITEM_COLS];
                            for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                    acc[ii][jj] = W(0);

                            for (int64_t kk = 0; kk < k; ++kk)
                            {
                                T reg_a[Configuration::K_ITEM_ROWS];
                                T reg_b[Configuration::K_ITEM_COLS];

                                // load_operand's zero fill is the tail guard, so no remainder loop is needed; see modules/kernels/blas_seam_kernels/README.md.
                                for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                    reg_a[ii] = load_operand(A, Indexing::lattice_coord(row0, ii, wg_rows), kk,
                                                             m, k, a_access);
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                    reg_b[jj] = load_operand(B, kk, Indexing::lattice_coord(col0, jj, wg_cols),
                                                             k, n, b_access);

                                for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                    for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                        acc[ii][jj] =
                                            Kernels::Detail::multiply_add(W(reg_a[ii]), W(reg_b[jj]), acc[ii][jj]);
                            }

                            for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                            {
                                const int64_t global_row = Indexing::lattice_coord(row0, ii, wg_rows);
                                if (global_row >= m)
                                    continue;

                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                {
                                    const int64_t global_col = Indexing::lattice_coord(col0, jj, wg_cols);
                                    if (global_col >= n)
                                        continue;

                                    const int64_t c_idx = c_access.index(global_row, global_col);

                                    // beta == 0 must not read the prior C value, which may be uninitialised; see modules/kernels/blas_seam_kernels/README.md.
                                    const T value = (beta == T(0))
                                        ? T(multiply(W(alpha), acc[ii][jj]))
                                        : T(multiply(W(alpha), acc[ii][jj]) +
                                            multiply(W(beta), W(C[c_idx])));

                                    C[c_idx] = epilogue(value, global_row, global_col);
                                }
                            }
                        });
                    });
                }

                /**
                 * @brief Holds the work-group geometry DEPTH_SPLIT launches one product with.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                struct DepthSplitPlan
                {
                    /** @brief Work-items in a work-group; 0 when the product keeps another variant. */
                    std::size_t width = 0;

                    /** @brief Work-items of a group that sit side by side along a row of op(B). */
                    std::size_t column_lanes = 1;

                    /** @brief Returns the work-items of a group that share the K extent. */
                    [[nodiscard]] constexpr std::size_t depth_lanes() const noexcept
                    {
                        return width / column_lanes;
                    }
                };

                /**
                 * @brief Plans DEPTH_SPLIT for one product; the width is 0 when the product keeps
                 *        one of the other two variants.
                 * @param b_rows_contiguous Whether neighbouring columns of op(B) are neighbouring elements.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] inline DepthSplitPlan plan_depth_split(const Device::Profile& profile,
                                                                     int64_t m, int64_t n, int64_t k,
                                                                     int64_t batch_size,
                                                                     bool b_rows_contiguous) noexcept
                {
                    using Tiled = GemmTile<T, GemmTileRole::Balanced>;
                    using Split = GemmDepthSplitTile<T>;

                    if (!profile.has_dedicated_local_memory)
                        return DepthSplitPlan{};

                    const std::size_t width = Reduce::group_width(profile);
                    if (!Device::hosts_local_tile(profile, {Split::local_mem_bytes(width), width}))
                        return DepthSplitPlan{};

                    // A tiled launch with fewer groups than compute units leaves units idle.
                    const int64_t units = static_cast<int64_t>(profile.compute_units);
                    const int64_t tiled_groups = batch_size *
                                                 Indexing::group_count(m, Tiled::K_BLOCK_M) *
                                                 Indexing::group_count(n, Tiled::K_BLOCK_N);
                    if (tiled_groups >= units)
                        return DepthSplitPlan{};

                    if (k < static_cast<int64_t>(width) * Split::K_MIN_ITEM_DEPTH)
                        return DepthSplitPlan{};

                    DepthSplitPlan plan{width, 1};
                    if (!b_rows_contiguous)
                        return plan;

                    // Column lanes double while every compute unit still has a group; see modules/kernels/blas_seam_kernels/README.md.
                    const int64_t row_blocks =
                        batch_size * Indexing::group_count(m, Split::K_ITEM_ROWS);
                    while (plan.column_lanes * 2 <= Split::K_MAX_COLUMN_LANES &&
                           plan.column_lanes * 2 <= width &&
                           row_blocks * Indexing::group_count(
                               n, static_cast<int64_t>(plan.column_lanes * 2) *
                                      Split::K_ITEM_COLS) >= units)
                        plan.column_lanes *= 2;

                    return plan;
                }

                /**
                 * @brief Computes GEMM with one work-group per block of C, whose work-items share
                 *        the K extent and fold their sums in a fixed-order tree.
                 * @pre plan is a return of plan_depth_split for this product with a non-zero width.
                 * @param beta Exactly zero skips reading C.
                 * @param c Must not overlap A or B.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] sycl::event gemm_depth_split(
                    sycl::queue& queue, DepthSplitPlan plan,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue)
                {
                    using W = Accumulator<T>;
                    using Configuration = GemmDepthSplitTile<T>;

                    const std::size_t width = plan.width;
                    const std::size_t column_lanes = plan.column_lanes;
                    const std::size_t depth_lanes = plan.depth_lanes();
                    const int64_t block_cols =
                        static_cast<int64_t>(column_lanes) * Configuration::K_ITEM_COLS;

                    const int64_t n_blocks = Indexing::group_count(n, block_cols);
                    const int64_t blocks =
                        Indexing::group_count(m, Configuration::K_ITEM_ROWS) * n_blocks;
                    const std::size_t global =
                        static_cast<std::size_t>(batch_size * blocks) * width;

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);

                        sycl::local_accessor<W, 1> tile(
                            sycl::range<1>(static_cast<std::size_t>(Configuration::K_BLOCK_ITEMS) *
                                           width),
                            h);

                        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(global),
                                                         sycl::range<1>(width)),
                                       [=](sycl::nd_item<1> item)
                        {
                            const int64_t group = static_cast<int64_t>(item.get_group(0));
                            const Indexing::SplitGroup owned = Indexing::split_group(group, blocks);
                            const int64_t batch_id = owned.batch;
                            const int64_t block = owned.block;
                            const std::size_t lane = item.get_local_id(0);

                            // Neighbouring work-items take neighbouring columns, then neighbouring K-steps; see modules/kernels/blas_seam_kernels/README.md.
                            const Indexing::SplitLane lanes = Indexing::split_lane(lane, column_lanes);
                            const std::size_t depth_lane = lanes.depth;

                            const Indexing::GridCoord origin = Indexing::split_origin(
                                block, n_blocks, Configuration::K_ITEM_ROWS, block_cols,
                                lanes.column, Configuration::K_ITEM_COLS);
                            const int64_t row0 = origin.row;
                            const int64_t col0 = origin.col;

                            const T* A = a + batch_id * str_a;
                            const T* B = b + batch_id * str_b;

                            // Only C is __restrict__: a and b may alias; see modules/kernels/blas_seam_kernels/README.md.
                            T* __restrict__ C = c + batch_id * str_c;

                            W acc[Configuration::K_ITEM_ROWS][Configuration::K_ITEM_COLS];
                            for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                    acc[ii][jj] = W(0);

                            const int64_t step = static_cast<int64_t>(depth_lanes);
                            for (int64_t kk = static_cast<int64_t>(depth_lane); kk < k; kk += step)
                            {
                                T reg_a[Configuration::K_ITEM_ROWS];
                                T reg_b[Configuration::K_ITEM_COLS];

                                for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                    reg_a[ii] = load_operand(A, row0 + ii, kk, m, k, a_access);
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                    reg_b[jj] = load_operand(B, kk, col0 + jj, k, n, b_access);

                                for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                    for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                        acc[ii][jj] =
                                            Kernels::Detail::multiply_add(W(reg_a[ii]), W(reg_b[jj]), acc[ii][jj]);
                            }

                            // Element e of a work-item's block keeps its partial at tile[e * width + lane].
                            for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                    tile[Indexing::partial_slot(
                                        static_cast<std::size_t>(Indexing::row_major_offset(
                                            ii, Configuration::K_ITEM_COLS, jj)),
                                        width, lane)] = acc[ii][jj];

                            sycl::group_barrier(item.get_group());

                            // depth_lanes is a power of two, so the halving tree pairs the depth lanes of one column lane in a fixed order.
                            for (std::size_t off = depth_lanes / 2; off > 0; off >>= 1)
                            {
                                if (depth_lane < off)
                                {
                                    for (std::size_t e = 0;
                                         e < static_cast<std::size_t>(Configuration::K_BLOCK_ITEMS);
                                         ++e)
                                        tile[Indexing::partial_slot(e, width, lane)] =
                                            tile[Indexing::partial_slot(e, width, lane)] +
                                            tile[Indexing::partial_slot(
                                                e, width,
                                                Indexing::fold_partner(lane, off, column_lanes))];
                                }
                                sycl::group_barrier(item.get_group());
                            }

                            // The work-items of depth lane 0 hold the sums and store their own blocks.
                            if (depth_lane != 0)
                                return;

                            for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                            {
                                const int64_t global_row = row0 + ii;
                                if (global_row >= m)
                                    continue;

                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                {
                                    const int64_t global_col = col0 + jj;
                                    if (global_col >= n)
                                        continue;

                                    const int64_t c_idx = c_access.index(global_row, global_col);
                                    const W sum = tile[Indexing::partial_slot(
                                        static_cast<std::size_t>(Indexing::row_major_offset(
                                            ii, Configuration::K_ITEM_COLS, jj)),
                                        width, lane)];

                                    // beta == 0 must not read the prior C value, which may be uninitialised; see modules/kernels/blas_seam_kernels/README.md.
                                    const T value = (beta == T(0))
                                        ? T(multiply(W(alpha), sum))
                                        : T(multiply(W(alpha), sum) +
                                            multiply(W(beta), W(C[c_idx])));

                                    C[c_idx] = epilogue(value, global_row, global_col);
                                }
                            }
                        });
                    });
                }

                /**
                 * @brief Notes the tiled kernel variant for one shape and runs it.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Epilogue>
                [[nodiscard]] sycl::event launch_local_tiled(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmLocalTiled);

                    return gemm_local_tiled<T, Shape>(
                        queue, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);
                }

                /**
                 * @brief Launches the tiled GEMM with the shape one role compiles to for T.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] sycl::event gemm_local_tiled_as(
                    GemmTileRole role, sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue)
                {
                    switch (role)
                    {
                        case GemmTileRole::Wide:
                            return launch_local_tiled<T, GemmTile<T, GemmTileRole::Wide>>(
                                queue, m, n, k, alpha, a, a_access, str_a, b, b_access,
                                str_b, beta, c, c_access, str_c, batch_size, deps, epilogue);
                        case GemmTileRole::Compact:
                            return launch_local_tiled<T, GemmTile<T, GemmTileRole::Compact>>(
                                queue, m, n, k, alpha, a, a_access, str_a, b, b_access,
                                str_b, beta, c, c_access, str_c, batch_size, deps, epilogue);
                        case GemmTileRole::Balanced:
                            break;
                    }
                    return launch_local_tiled<T, GemmTile<T, GemmTileRole::Balanced>>(
                        queue, m, n, k, alpha, a, a_access, str_a, b,
                        b_access, str_b, beta, c, c_access, str_c, batch_size, deps, epilogue);
                }

                /**
                 * @brief Returns the DataType of an element type the tiled GEMM is compiled for.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] inline constexpr Core::DataType gemm_tile_dtype() noexcept
                {
                    if constexpr (std::is_same<T, sycl::half>::value)
                        return Core::DataType::Half;
                    else if constexpr (std::is_same<T, double>::value)
                        return Core::DataType::Float64;
                    else if constexpr (std::is_same<T, std::complex<float>>::value)
                        return Core::DataType::Complex32;
                    else if constexpr (std::is_same<T, std::complex<double>>::value)
                        return Core::DataType::Complex64;
                    else
                        return Core::DataType::Float32;
                }

            } // namespace Detail

            /**
             * @brief Computes `C = Epilogue(alpha * X * Y + beta * C)` over access bricks, with the kernel selected.
             * @tparam AccessA Brick with `T at(const T*, int64_t, int64_t) const`; AccessB too.
             * @param beta Exactly zero skips reading C.
             * @param c Must not overlap a or b.
             * @param strategy The kernel to run; the default leaves the choice to the profile.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename AccessA, typename AccessB,
                     typename Epilogue = GemmIdentityEpilogue>
            [[nodiscard]] sycl::event gemm_accessed(sycl::queue& queue,
                            int64_t m, int64_t n, int64_t k,
                            T alpha, const T* a, AccessA a_access, int64_t str_a,
                            const T* b, AccessB b_access, int64_t str_b,
                            T beta, T* c, OperandAccess c_access, int64_t str_c,
                            int64_t batch_size, const std::vector<sycl::event>& deps,
                            Epilogue epilogue = Epilogue{},
                            GemmStrategy strategy = GemmStrategy::automatic())
            {
                using Balanced = GemmTile<T, GemmTileRole::Balanced>;

                const Device::Profile& profile = Device::profile_for(queue);

                if (strategy.kind == GemmStrategyKind::LocalTiled)
                    return Detail::gemm_local_tiled_as<T>(
                        strategy.role, queue, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);

                if (strategy.kind == GemmStrategyKind::NoLocal)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmNoLocal);

                    return Detail::gemm_no_local<T>(
                        queue, profile, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);
                }

                // HALF on two strided operands goes to the matrix units where they fit.
                if constexpr (std::is_same<T, sycl::half>::value &&
                              std::is_same<AccessA, OperandAccess>::value &&
                              std::is_same<AccessB, OperandAccess>::value)
                {
                    if (Detail::joint_matrix_fits(profile, m, n, k, a, a_access, str_a, b,
                                                  b_access, str_b))
                    {
                        Device::note_kernel_variant(Device::KernelVariant::GemmJointMatrix);
                        return gemm_joint_matrix(queue, m, n, k, alpha, a, a_access, str_a, b,
                                                 b_access, str_b, beta, c, c_access, str_c,
                                                 batch_size, deps, epilogue);
                    }
                }

                const Detail::DepthSplitPlan split = Detail::plan_depth_split<T>(
                    profile, m, n, k, batch_size, Detail::has_contiguous_rows(b_access));
                if (split.width != 0)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmDepthSplit);

                    return Detail::gemm_depth_split<T>(
                        queue, split, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);
                }

                // Every variant is instantiated here, whichever branch runs; see modules/kernels/blas_seam_kernels/README.md.
                if (profile.has_dedicated_local_memory)
                {
                    const GemmTileChoice choice = choose_gemm_tile(
                        profile, gemm_tile_traits<T>(),
                        GemmTileProduct{m, n, k, batch_size, Detail::gemm_tile_dtype<T>()},
                        Device::gemm_tile_pin());
                    Detail::process_gemm_fallback_log().warn_rejected_gemm_tile_pin(choice.pin);
                    Detail::process_gemm_fallback_log().state_applied_gemm_tile_pin(choice, m, n, k);

                    if (choice.role)
                        return Detail::gemm_local_tiled_as<T>(
                            *choice.role, queue, m, n, k,
                            alpha, a, a_access, str_a,
                            b, b_access, str_b,
                            beta, c, c_access, str_c,
                            batch_size, deps, epilogue);

                    Detail::process_gemm_fallback_log().warn_no_local_fallback(
                        profile, Balanced::local_mem_bytes(), Balanced::K_WG_ITEMS);
                }

                Device::note_kernel_variant(Device::KernelVariant::GemmNoLocal);

                return Detail::gemm_no_local<T>(
                    queue, profile, m, n, k,
                    alpha, a, a_access, str_a,
                    b, b_access, str_b,
                    beta, c, c_access, str_c,
                    batch_size, deps, epilogue);
            }

            /**
             * @brief Computes `C = Epilogue(alpha * op(A) * op(B) + beta * C)` with the kernel the profile selects.
             * @tparam Epilogue Functor `T operator()(T value, int64_t row, int64_t col) const`, applied before a store.
             * @param beta Exactly zero skips reading C.
             * @param c Must not overlap A or B.
             * @param strategy The kernel to run; the default leaves the choice to the profile.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename Epilogue = GemmIdentityEpilogue>
            [[nodiscard]] sycl::event gemm(sycl::queue& queue, Core::Layout layout,
                            Core::Transpose transA, Core::Transpose transB,
                            int64_t m, int64_t n, int64_t k,
                            T alpha, const T* a, int64_t lda, int64_t str_a,
                            const T* b, int64_t ldb, int64_t str_b,
                            T beta, T* c, int64_t ldc, int64_t str_c,
                            int64_t batch_size, const std::vector<sycl::event>& deps,
                            Epilogue epilogue = Epilogue{},
                            GemmStrategy strategy = GemmStrategy::automatic())
            {
                // C is never transposed in BLAS, so it only ever sees the layout.
                return gemm_accessed<T>(queue, m, n, k,
                                        alpha, a, operand_access(layout, transA, lda), str_a,
                                        b, operand_access(layout, transB, ldb), str_b,
                                        beta, c,
                                        operand_access(layout, Core::Transpose::NoTrans, ldc),
                                        str_c, batch_size, deps, epilogue, strategy);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
