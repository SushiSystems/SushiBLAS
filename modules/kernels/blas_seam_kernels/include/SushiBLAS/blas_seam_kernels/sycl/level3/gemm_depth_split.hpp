/**************************************************************************/
/* gemm_depth_split.hpp                                                   */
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
 * @file gemm_depth_split.hpp
 * @brief Declares the GEMM kernel whose work-items share the K extent of one block of C.
 * @author Mustafa Garip
 * @see modules/kernels/blas_seam_kernels/include/SushiBLAS/blas_seam_kernels/level3/gemm_depth_split_plan.hpp
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_split_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_block_bricks.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                using Kernels::DepthSplitPlan;
                using Kernels::GemmDepthSplitTile;
                using Kernels::K_DEPTH_SPLIT_ACC_BYTES;
                using Kernels::plan_depth_split;

                /**
                 * @brief Computes op(A) * op(B) one block of C per work-group, its work-items
                 *        sharing K in a fixed-order fold, and hands each sum to a store.
                 * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col, sum)`.
                 * @pre plan is a return of plan_depth_split for this product with a non-zero width.
                 * @param c Must not overlap A or B.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] sycl::event gemm_depth_split_stored(
                    sycl::queue& queue, DepthSplitPlan plan,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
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

                            // The test reads only group coordinates, so a whole group leaves before any barrier.
                            const Indexing::GridCoord group_origin = Indexing::split_origin(
                                block, n_blocks, Configuration::K_ITEM_ROWS, block_cols, 0,
                                Configuration::K_ITEM_COLS);
                            if (!store.wants(group_origin.row, Configuration::K_ITEM_ROWS,
                                             group_origin.col, block_cols))
                                return;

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
                            SUSHIBLAS_INLINE_CALL clear_block<false>(acc);

                            const int64_t step = static_cast<int64_t>(depth_lanes);
                            for (int64_t kk = static_cast<int64_t>(depth_lane); kk < k; kk += step)
                            {
                                T reg_a[Configuration::K_ITEM_ROWS];
                                T reg_b[Configuration::K_ITEM_COLS];

                                for (int ii = 0; ii < Configuration::K_ITEM_ROWS; ++ii)
                                    reg_a[ii] = load_operand(A, row0 + ii, kk, m, k, a_access);
                                for (int jj = 0; jj < Configuration::K_ITEM_COLS; ++jj)
                                    reg_b[jj] = load_operand(B, kk, col0 + jj, k, n, b_access);

                                SUSHIBLAS_INLINE_CALL outer_product_add<false>(acc, reg_a, reg_b);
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

                            SUSHIBLAS_INLINE_CALL store_block<false, Configuration::K_ITEM_ROWS,
                                        Configuration::K_ITEM_COLS>(
                                store, C, m, n,
                                [&](int ii) { return row0 + ii; },
                                [&](int jj) { return col0 + jj; },
                                [&](int ii, int jj)
                                {
                                    return W(tile[Indexing::partial_slot(
                                        static_cast<std::size_t>(Indexing::row_major_offset(
                                            ii, Configuration::K_ITEM_COLS, jj)),
                                        width, lane)]);
                                });
                        });
                    });
                }

                /**
                 * @brief Computes GEMM on gemm_depth_split_stored through a GemmStore.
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
                    return gemm_depth_split_stored<T>(
                        queue, plan, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, GemmStore<T, Epilogue>(alpha, beta, c_access, epilogue));
                }

            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
