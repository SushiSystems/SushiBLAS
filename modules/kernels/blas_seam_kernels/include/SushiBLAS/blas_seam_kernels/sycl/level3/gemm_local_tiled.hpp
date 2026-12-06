/**************************************************************************/
/* gemm_local_tiled.hpp                                                   */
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
 * @file gemm_local_tiled.hpp
 * @brief Declares the GEMM kernel that tiles its operands through local memory.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/blas_seam_kernels_log_category.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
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
                /**
                 * @brief Holds the accumulator byte budget per work-item of the LOCAL_TILED variant.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                inline constexpr std::size_t K_LOCAL_ACC_BYTES = 256;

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
                 * @brief Computes op(A) * op(B) by tiling both through local memory and hands each sum to a store.
                 * @tparam Shape A GemmTileShape of T; every geometry constant and the pipeline come from it.
                 * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col, sum)`, both forced inline.
                 * @pre The local allocation fits the device; the caller checks this before it calls.
                 * @param slices Cuts of whole K tiles; slice s of entry i writes c + i*str_c + s*c_stride.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Store>
                [[nodiscard]] sycl::event gemm_local_tiled_stored(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Store store, DepthSlices slices = DepthSlices{})
                {
                    using W = Accumulator<T>;
                    using Configuration = Shape;
                    using Pipeline = typename Configuration::Pipeline;
                    using Fetch = typename Configuration::Fetch;
                    constexpr int K_FRAGMENT = Configuration::K_FRAGMENT;
                    using Fragment = LocalFragment<T, K_FRAGMENT>;
                    using Element = typename Fragment::Element;

                    SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY, Device::hosts_local_tile(
                                  Device::profile_for(queue),
                                  {Configuration::local_mem_bytes(),
                                   static_cast<std::size_t>(Configuration::K_WG_ITEMS)}),
                              "gemm_local_tiled_stored launched on a device that cannot host its local tile");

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

                            // The test reads only group coordinates, so a whole group leaves before any barrier.
                            if (!store.wants(row0, Configuration::K_BLOCK_M, col0,
                                             Configuration::K_BLOCK_N))
                                return;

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
                            SUSHIBLAS_INLINE_CALL clear_block<true>(acc);

                            StagedShare<T, Configuration::K_BLOCK_M, Configuration::K_TILE_K,
                                        Configuration::K_WG_ITEMS>
                                share_a;
                            StagedShare<T, Configuration::K_TILE_K, Configuration::K_BLOCK_N,
                                        Configuration::K_WG_ITEMS>
                                share_b;

                            // A group stages K_BLOCK_M x K_TILE_K of A, K_TILE_K x K_BLOCK_N of B.
                            const auto fetch_tiles = [&](int64_t k0)
                            {
                                fetch_block<Fetch>(share_a, local_linear, A, row0, k0, m, k,
                                                   a_access, a_plan);
                                fetch_block<Fetch>(share_b, local_linear, B, k0, col0, k, n,
                                                   b_access, b_plan);
                            };

                            Pipeline::before_first_tile(depth.begin < depth.end, [&]
                            {
                                Fetch::call(fetch_tiles, depth.begin);
                            });

                            // One local buffer and two barriers per K-step; see modules/kernels/blas_seam_kernels/README.md.
                            for (int64_t k0 = depth.begin; k0 < depth.end;
                                 k0 += Configuration::K_TILE_K)
                            {
                                Pipeline::before_deposit([&]
                                {
                                    Fetch::call(fetch_tiles, k0);
                                });
                                deposit_block(write_a, share_a, local_linear, a_plan);
                                deposit_block(write_b, share_b, local_linear, b_plan);

                                sycl::group_barrier(item.get_group());

                                Pipeline::after_publish(k0 + Configuration::K_TILE_K < depth.end, [&]
                                {
                                    Fetch::call(fetch_tiles, k0 + Configuration::K_TILE_K);
                                });

                                // Staged out-of-range elements are zero, so the full K_TILE_K width sums exactly; see modules/kernels/blas_seam_kernels/README.md.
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

                                    SUSHIBLAS_INLINE_CALL outer_product_add<true>(acc, reg_a, reg_b);
                                }

                                sycl::group_barrier(item.get_group());
                            }

                            SUSHIBLAS_INLINE_CALL store_block<true, Configuration::K_ITEM_ROWS,
                                        Configuration::K_ITEM_COLS>(
                                store, C, m, n,
                                [&](int ii)
                                {
                                    return row0 + Indexing::fragment_coord(
                                        local_row, ii, K_FRAGMENT, Configuration::K_WG_ROWS);
                                },
                                [&](int jj)
                                {
                                    return col0 + Indexing::fragment_coord(
                                        local_col, jj, K_FRAGMENT, Configuration::K_WG_COLS);
                                },
                                [&](int ii, int jj) { return acc[ii][jj]; });
                        });
                    });
                }

                /**
                 * @brief Computes GEMM by tiling A and B through local memory, for devices with real scratchpad memory.
                 * @tparam Shape A GemmTileShape of T; every geometry constant and the pipeline come from it.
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
                    return gemm_local_tiled_stored<T, Shape>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, GemmStore<T, Epilogue>(alpha, beta, c_access, epilogue),
                        slices);
                }

            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
