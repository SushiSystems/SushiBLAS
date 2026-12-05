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
 * @brief Declares the GEMM kernel whose work-items share the K extent of one block of C, and its plan.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>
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
                /**
                 * @brief Holds the accumulator byte budget per work-item of the DEPTH_SPLIT variant.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                inline constexpr std::size_t K_DEPTH_SPLIT_ACC_BYTES = 64;

                /**
                 * @brief Holds the compile-time geometry of the DEPTH_SPLIT variant for element type T.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                struct GemmDepthSplitTile
                {
                    /** @brief Rows of C accumulated privately by one work-item. */
                    static constexpr int K_ITEM_ROWS = register_block_dim<Accumulator<T>>(K_DEPTH_SPLIT_ACC_BYTES, 4);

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
                 * @param tiled The sizes of the tiled shape the product would otherwise launch with.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] inline DepthSplitPlan plan_depth_split(const Device::Profile& profile,
                                                                     int64_t m, int64_t n, int64_t k,
                                                                     int64_t batch_size,
                                                                     bool b_rows_contiguous,
                                                                     const GemmTileTraits& tiled) noexcept
                {
                    using Split = GemmDepthSplitTile<T>;

                    if (!profile.has_dedicated_local_memory)
                        return DepthSplitPlan{};

                    const std::size_t width = Reduce::group_width(profile);
                    if (!Device::hosts_local_tile(profile, {Split::local_mem_bytes(width), width}))
                        return DepthSplitPlan{};

                    // A tiled launch with fewer groups than compute units leaves units idle.
                    const int64_t units = static_cast<int64_t>(profile.compute_units);
                    const int64_t tiled_groups = batch_size *
                                                 Indexing::group_count(m, tiled.block_m) *
                                                 Indexing::group_count(n, tiled.block_n);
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

                    const GemmStore<T, Epilogue> store(alpha, beta, c_access, epilogue);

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

                                    const W sum = tile[Indexing::partial_slot(
                                        static_cast<std::size_t>(Indexing::row_major_offset(
                                            ii, Configuration::K_ITEM_COLS, jj)),
                                        width, lane)];

                                    store(C, global_row, global_col, sum);
                                }
                            }
                        });
                    });
                }

            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
