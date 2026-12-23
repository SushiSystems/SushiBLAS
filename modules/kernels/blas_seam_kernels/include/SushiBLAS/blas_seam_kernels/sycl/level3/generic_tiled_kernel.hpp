/**************************************************************************/
/* generic_tiled_kernel.hpp                                               */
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
/**************************************************************************/

/**
 * @file generic_tiled_kernel.hpp
 * @brief Declares the tiled kernel that takes every element type, stride and access brick.
 * @author Mustafa Garip
 * @see modules/kernels/blas_seam_kernels/README.md
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_sub_group_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_pipeline.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_block_bricks.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Sums a block of C in each work-group from one staged K tile, whatever the
                 *        element type, the strides and the access bricks are.
                 * @tparam Shape A GemmTileShape of T.
                 */
                template<typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Out, typename Store>
                struct GenericTiledKernel
                {
                    /** @brief Names the reads and writes of a tile's fragments. */
                    using Fragment = LocalFragment<T, Shape::K_FRAGMENT>;

                    using Element = typename Fragment::Element; /**< What a tile holds. */

                    /** @brief Fragments of the A tile, one line of rows for each K-step. */
                    static constexpr int K_STAGE_A_FRAGS =
                        Shape::K_TILE_K * Shape::K_TILE_A_LD / Shape::K_FRAGMENT;

                    /** @brief Fragments of the B tile. */
                    static constexpr int K_STAGE_B_FRAGS =
                        Shape::K_TILE_K * Shape::K_TILE_B_LD / Shape::K_FRAGMENT;

                    int64_t m;          /**< Rows of C. */
                    int64_t n;          /**< Columns of C. */
                    int64_t k;          /**< Depth of the product. */
                    const T* a;         /**< First element of A; may alias B. */
                    AccessA a_access;   /**< How op(A) is read. */
                    int64_t str_a;      /**< Batch stride of A. */
                    StagePlan a_plan;   /**< How A is staged. */
                    const T* b;         /**< First element of B; may alias A. */
                    AccessB b_access;   /**< How op(B) is read. */
                    int64_t str_b;      /**< Batch stride of B. */
                    StagePlan b_plan;   /**< How B is staged. */
                    Out* c;             /**< First element of C. */
                    int64_t str_c;      /**< Batch stride of C. */
                    Store store;        /**< Takes each finished sum of C. */
                    DepthSlices slices; /**< The K-slices summed into separate partials. */
                    sycl::local_accessor<Element, 1> tile_a; /**< The A tile. */
                    sycl::local_accessor<Element, 1> tile_b; /**< The B tile. */

                    /**
                     * @brief Computes one block of C, the sub-groups laid out for Lanes items.
                     * @tparam Lanes Read by the 16 x 16 shapes; 16, 32 or 64.
                     */
                    template<int Lanes>
                    SUSHIBLAS_ALWAYS_INLINE void run(sycl::nd_item<3> item) const
                    {
                        using W = Accumulator<T>;
                        using Fetch = typename Shape::Fetch;
                        constexpr bool K_PREFETCHED =
                            std::is_same<typename Shape::Pipeline, GemmPrefetchedPipeline>::value;

                        const Indexing::SliceGroup owner = Indexing::slice_group(
                            static_cast<int64_t>(item.get_group(0)), slices.count);
                        const Indexing::DepthRange depth =
                            Indexing::slice_depth_range(owner.slice, slices.depth, k);

                        const int64_t n_grps = static_cast<int64_t>(item.get_group_range(2));
                        const Indexing::BlockCoord block = Indexing::swizzled_block(
                            static_cast<int64_t>(item.get_group(1)) * n_grps +
                                static_cast<int64_t>(item.get_group(2)),
                            static_cast<int64_t>(item.get_group_range(1)), n_grps);

                        const int64_t row0 =
                            Indexing::block_origin(block.row, Shape::K_BLOCK_M, 0);
                        const int64_t col0 =
                            Indexing::block_origin(block.col, Shape::K_BLOCK_N, 0);

                        // The test reads only group coordinates, so a whole group leaves together.
                        if (!store.wants(row0, Shape::K_BLOCK_M, col0, Shape::K_BLOCK_N))
                            return;

                        const int raw_row = static_cast<int>(item.get_local_id(1));
                        const int raw_col = static_cast<int>(item.get_local_id(2));
                        const int tid = static_cast<int>(
                            Indexing::row_major_offset(raw_row, Shape::K_WG_COLS, raw_col));

                        int local_row = raw_row;
                        int local_col = raw_col;
                        if constexpr (Shape::K_WG_ROWS == 16 && Shape::K_WG_COLS == 16)
                        {
                            local_row = SubGroupTileLayout<Lanes, 16, 16>::row_of(tid);
                            local_col = SubGroupTileLayout<Lanes, 16, 16>::col_of(tid);
                        }

                        const T* A = a + owner.batch * str_a;
                        const T* B = b + owner.batch * str_b;
                        Out* __restrict__ C =
                            c + owner.batch * str_c + owner.slice * slices.c_stride;

                        W acc[Shape::K_ITEM_ROWS][Shape::K_ITEM_COLS];
                        SUSHIBLAS_INLINE_CALL clear_block<true>(acc);

                        StagedShare<T, Shape::K_BLOCK_M, Shape::K_TILE_K, Shape::K_WG_ITEMS>
                            share_a;
                        StagedShare<T, Shape::K_TILE_K, Shape::K_BLOCK_N, Shape::K_WG_ITEMS>
                            share_b;

                        const TileWriter<T, Shape::K_FRAGMENT, Shape::K_TILE_A_LD, true,
                                         sycl::local_accessor<Element, 1>>
                            write_a{tile_a, 0};
                        const TileWriter<T, Shape::K_FRAGMENT, Shape::K_TILE_B_LD, false,
                                         sycl::local_accessor<Element, 1>>
                            write_b{tile_b, 0};

                        if constexpr (K_PREFETCHED)
                        {
                            if (depth.begin < depth.end)
                            {
                                fetch_block<Fetch>(share_a, tid, A, row0, depth.begin, m,
                                                   depth.end, a_access, a_plan);
                                fetch_block<Fetch>(share_b, tid, B, depth.begin, col0, depth.end,
                                                   n, b_access, b_plan);
                            }
                        }

                        for (int64_t k0 = depth.begin; k0 < depth.end; k0 += Shape::K_TILE_K)
                        {
                            if constexpr (!K_PREFETCHED)
                            {
                                fetch_block<Fetch>(share_a, tid, A, row0, k0, m, depth.end,
                                                   a_access, a_plan);
                                fetch_block<Fetch>(share_b, tid, B, k0, col0, depth.end, n,
                                                   b_access, b_plan);
                            }
                            deposit_block(write_a, share_a, tid, a_plan);
                            deposit_block(write_b, share_b, tid, b_plan);
                            sycl::group_barrier(item.get_group());

                            if constexpr (K_PREFETCHED)
                            {
                                const int64_t next_k0 = k0 + Shape::K_TILE_K;
                                if (next_k0 < depth.end)
                                {
                                    fetch_block<Fetch>(share_a, tid, A, row0, next_k0, m,
                                                       depth.end, a_access, a_plan);
                                    fetch_block<Fetch>(share_b, tid, B, next_k0, col0, depth.end,
                                                       n, b_access, b_plan);
                                }
                            }

                            #pragma unroll
                            for (int kk = 0; kk < Shape::K_TILE_K; ++kk)
                            {
                                T reg_a[Shape::K_ITEM_ROWS];
                                T reg_b[Shape::K_ITEM_COLS];
                                load_line<Shape::K_TILE_A_LD, Shape::K_WG_ROWS>(tile_a, kk,
                                                                                local_row, reg_a);
                                load_line<Shape::K_TILE_B_LD, Shape::K_WG_COLS>(tile_b, kk,
                                                                                local_col, reg_b);
                                SUSHIBLAS_INLINE_CALL outer_product_add<true>(acc, reg_a, reg_b);
                            }
                            sycl::group_barrier(item.get_group());
                        }

                        SUSHIBLAS_INLINE_CALL store_block<true, Shape::K_ITEM_ROWS,
                                                          Shape::K_ITEM_COLS>(
                            store, C, m, n,
                            [&](int ii)
                            {
                                return row0 + Indexing::fragment_coord(
                                    local_row, ii, Shape::K_FRAGMENT, Shape::K_WG_ROWS);
                            },
                            [&](int jj)
                            {
                                return col0 + Indexing::fragment_coord(
                                    local_col, jj, Shape::K_FRAGMENT, Shape::K_WG_COLS);
                            },
                            [&](int ii, int jj) { return acc[ii][jj]; });
                    }

                    /** @brief Computes one block of C, laid out for the width of this pass. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<3> item) const
                    {
                        run<K_PASS_TILE_LANES>(item);
                    }

                    private:
                        /**
                         * @brief Loads the N elements item @p local reads of line @p kk of a tile.
                         * @tparam Lead Elements between two lines; WgEdge items along a line.
                         */
                        template<int Lead, int WgEdge, int N>
                        SUSHIBLAS_ALWAYS_INLINE static void load_line(
                            const sycl::local_accessor<Element, 1>& tile, int kk, int local,
                            T (&reg)[N]) noexcept
                        {
                            #pragma unroll
                            for (int i = 0; i < N; i += Shape::K_FRAGMENT)
                                Fragment::load(tile,
                                               static_cast<int>(Indexing::row_major_offset(
                                                   kk, Lead,
                                                   Indexing::fragment_coord(
                                                       local, i, Shape::K_FRAGMENT, WgEdge))),
                                               reg + i);
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
