/**************************************************************************/
/* gemm_no_local.hpp                                                      */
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
 * @file gemm_no_local.hpp
 * @brief Declares the GEMM kernel that reads its operands from global memory, without local memory.
 * @author Mustafa Garip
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
#include <SushiBLAS/launch/outer_groups.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_shape.hpp>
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
                 * @brief Submits one no-local launch over batch_size entries.
                 * @pre As gemm_no_local_stored, and batch_size is at most K_MOST_OUTER_GROUPS.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] sycl::event submit_no_local(
                    sycl::queue& queue, const Device::Profile& profile,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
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

                            // No barrier follows, so a work-item may leave alone; it asks about its whole group's block.
                            if (!store.wants(Indexing::block_origin(
                                                 static_cast<int64_t>(item.get_group(1)), block_m, 0),
                                             block_m,
                                             Indexing::block_origin(
                                                 static_cast<int64_t>(item.get_group(2)), block_n, 0),
                                             block_n))
                                return;

                            const T* A = a + batch_id * str_a;
                            const T* B = b + batch_id * str_b;

                            // Only C is __restrict__, because a and b may alias each other; see modules/kernels/blas_seam_kernels/README.md.
                            T* __restrict__ C = c + batch_id * str_c;

                            W acc[Configuration::K_ITEM_ROWS][Configuration::K_ITEM_COLS];
                            SUSHIBLAS_INLINE_CALL clear_block<false>(acc);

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

                                SUSHIBLAS_INLINE_CALL outer_product_add<false>(acc, reg_a, reg_b);
                            }

                            SUSHIBLAS_INLINE_CALL store_block<false, Configuration::K_ITEM_ROWS,
                                        Configuration::K_ITEM_COLS>(
                                store, C, m, n,
                                [&](int ii) { return Indexing::lattice_coord(row0, ii, wg_rows); },
                                [&](int jj) { return Indexing::lattice_coord(col0, jj, wg_cols); },
                                [&](int ii, int jj) { return acc[ii][jj]; });
                        });
                    });
                }

                /**
                 * @brief Computes op(A) * op(B) without local memory or barriers and hands each sum to a store.
                 * @tparam Store As gemm_local_tiled_stored takes it.
                 * @param c Must not overlap A or B.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Store>
                [[nodiscard]] sycl::event gemm_no_local_stored(
                    sycl::queue& queue, const Device::Profile& profile,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store)
                {
                    return Launch::Detail::submit_in_batches(
                        batch_size, most_batch_entries(DepthSlices{}), deps,
                        [&](int64_t first, int64_t entries, const std::vector<sycl::event>& after)
                    {
                        return submit_no_local<T>(queue, profile, m, n, k, a + first * str_a,
                                                  a_access, str_a, b + first * str_b, b_access,
                                                  str_b, c + first * str_c, str_c, entries, after,
                                                  store);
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
                    return gemm_no_local_stored<T>(
                        queue, profile, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, GemmStore<T, Epilogue>(alpha, beta, c_access, epilogue));
                }

            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
