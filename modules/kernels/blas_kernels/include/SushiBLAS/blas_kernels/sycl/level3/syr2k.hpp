/**************************************************************************/
/* syr2k.hpp                                                              */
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
 * @file syr2k.hpp
 * @brief Defines the SYCL kernel of SYR2K and, under a conjugation policy, of HER2K.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/blend_index.hpp>
#include <SushiBLAS/blas_kernels/rank_update_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Holds SYR2K's tile geometry: two register blocks in GEMM's byte budget.
                 * @see kernels/README.md
                 */
                template<typename T>
                struct Syr2kTileConfig
                {
                    /** @brief Rows of C accumulated privately by one work-item. */
                    static constexpr int64_t K_ITEM_ROWS =
                        register_block_dim<Accumulator<T>>(K_LOCAL_ACC_BYTES / 2, 4);

                    /** @brief Columns of C accumulated privately by one work-item. */
                    static constexpr int64_t K_ITEM_COLS = K_ITEM_ROWS;

                    /** @brief Work-items down the row axis of a work-group. */
                    static constexpr int64_t K_WG_ROWS = 8;

                    /** @brief Work-items across the column axis of a work-group. */
                    static constexpr int64_t K_WG_COLS = 8;

                    /** @brief Work-items per work-group. */
                    static constexpr int64_t K_WG_ITEMS = K_WG_ROWS * K_WG_COLS;

                    /** @brief Rows of C covered by one work-group. */
                    static constexpr int64_t K_BLOCK_M = K_ITEM_ROWS * K_WG_ROWS;

                    /** @brief Columns of C covered by one work-group. */
                    static constexpr int64_t K_BLOCK_N = K_ITEM_COLS * K_WG_COLS;

                    /** @brief K-extent staged into local memory per iteration. */
                    static constexpr int64_t K_TILE_K = 16;

                    /** @brief Returns the bytes of local memory the four tiles of a group take. */
                    [[nodiscard]] static constexpr std::size_t local_mem_bytes() noexcept
                    {
                        return 2 * static_cast<std::size_t>(K_BLOCK_M * K_TILE_K + K_TILE_K * K_BLOCK_N) *
                               sizeof(T);
                    }
                };
            } // namespace Detail

            /**
             * @brief Names the work-group tile SYR2K stages in local memory, per element type.
             * @see kernels/README.md
             */
            struct Syr2kTile
            {
                /** @brief Returns what the tile of element type T needs from a device. */
                template<typename T>
                [[nodiscard]] static constexpr Device::LocalTileDemand demand() noexcept
                {
                    using Configuration = Detail::Syr2kTileConfig<T>;
                    return Device::LocalTileDemand{
                        Configuration::local_mem_bytes(),
                        static_cast<std::size_t>(Configuration::K_WG_ITEMS)};
                }
            };

            /**
             * @brief Computes C = alpha * op(A) * Conj(op(B))^T
             *        + Conj(alpha) * op(B) * Conj(op(A))^T + beta * C on one triangle of C.
             * @tparam Conj Unconjugated for SYR2K, Conjugated for HER2K.
             * @tparam Scalar The type of beta: T for SYR2K, the real component type for HER2K.
             * @throws std::runtime_error if the device cannot host Syr2kTile::demand<T>().
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            [[nodiscard]] sycl::event syr2k(sycl::queue& queue, Core::Layout layout,
                                            Core::Uplo uplo, Core::Transpose trans,
                                            int64_t n, int64_t k,
                                            T alpha, const T* a, int64_t lda, int64_t str_a,
                                            const T* b, int64_t ldb, int64_t str_b,
                                            Scalar beta, T* c, int64_t ldc, int64_t str_c,
                                            int64_t batch_size,
                                            const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;
                using WS = Accumulator<Scalar>;
                using Configuration = Detail::Syr2kTileConfig<T>;
                constexpr int64_t K_ITEM_ROWS = Configuration::K_ITEM_ROWS;
                constexpr int64_t K_ITEM_COLS = Configuration::K_ITEM_COLS;
                constexpr int64_t K_WG_ROWS = Configuration::K_WG_ROWS;
                constexpr int64_t K_WG_COLS = Configuration::K_WG_COLS;
                constexpr int64_t K_WG_ITEMS = Configuration::K_WG_ITEMS;
                constexpr int64_t K_BLOCK_M = Configuration::K_BLOCK_M;
                constexpr int64_t K_BLOCK_N = Configuration::K_BLOCK_N;
                constexpr int64_t K_TILE_K = Configuration::K_TILE_K;

                const Device::Profile& profile = Device::profile_for(queue);
                const Device::LocalTileDemand demand = Syr2kTile::demand<T>();
                SB_THROW_IF(!Device::hosts_local_tile(profile, demand),
                            "SYCL SYR2K stages {} B of local memory in {}-item work-groups; the "
                            "device offers {} B and {}.",
                            demand.local_bytes, demand.work_group_items,
                            profile.local_mem_bytes, profile.max_work_group_size);

                const bool upper = (uplo == Core::Uplo::Upper);
                const OperandAccess a_rows = operand_access(layout, trans, lda);
                const OperandAccess b_rows = operand_access(layout, trans, ldb);
                const OperandAccess a_cols = a_rows.transposed();
                const OperandAccess b_cols = b_rows.transposed();
                const OperandAccess c_access =
                    operand_access(layout, Core::Transpose::NoTrans, ldc);

                const int64_t row_groups = Indexing::group_count(n, K_BLOCK_M);
                const int64_t col_groups = Indexing::group_count(n, K_BLOCK_N);

                const sycl::range<3> global(static_cast<std::size_t>(batch_size),
                                            static_cast<std::size_t>(row_groups * K_WG_ROWS),
                                            static_cast<std::size_t>(col_groups * K_WG_COLS));
                const sycl::range<3> local(1, static_cast<std::size_t>(K_WG_ROWS),
                                           static_cast<std::size_t>(K_WG_COLS));

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);

                    const sycl::range<1> row_tile(static_cast<std::size_t>(K_BLOCK_M * K_TILE_K));
                    const sycl::range<1> col_tile(static_cast<std::size_t>(K_TILE_K * K_BLOCK_N));
                    sycl::local_accessor<T, 1> tile_a_rows(row_tile, h);
                    sycl::local_accessor<T, 1> tile_b_rows(row_tile, h);
                    sycl::local_accessor<T, 1> tile_a_cols(col_tile, h);
                    sycl::local_accessor<T, 1> tile_b_cols(col_tile, h);

                    h.parallel_for(sycl::nd_range<3>(global, local), [=](sycl::nd_item<3> item)
                    {
                        const int64_t batch_id = static_cast<int64_t>(item.get_group(0));
                        const int64_t row0 = Indexing::block_origin(
                            static_cast<int64_t>(item.get_group(1)), K_BLOCK_M, 0);
                        const int64_t col0 = Indexing::block_origin(
                            static_cast<int64_t>(item.get_group(2)), K_BLOCK_N, 0);
                        const int64_t local_row = static_cast<int64_t>(item.get_local_id(1));
                        const int64_t local_col = static_cast<int64_t>(item.get_local_id(2));
                        const int64_t local_linear =
                            Indexing::row_major_offset(local_row, K_WG_COLS, local_col);

                        const T* A = a + batch_id * str_a;
                        const T* B = b + batch_id * str_b;
                        T* C = c + batch_id * str_c;

                        // Every item of a group shares this test, so none waits at a barrier alone.
                        const bool tile_wanted =
                            Indexing::block_touches_triangle(upper, row0, K_BLOCK_M, col0,
                                                             K_BLOCK_N);
                        if (!tile_wanted)
                            return;

                        W acc_ab[K_ITEM_ROWS][K_ITEM_COLS];
                        W acc_ba[K_ITEM_ROWS][K_ITEM_COLS];
                        for (int64_t ii = 0; ii < K_ITEM_ROWS; ++ii)
                        {
                            for (int64_t jj = 0; jj < K_ITEM_COLS; ++jj)
                            {
                                acc_ab[ii][jj] = W(0);
                                acc_ba[ii][jj] = W(0);
                            }
                        }

                        for (int64_t k0 = 0; k0 < k; k0 += K_TILE_K)
                        {
                            for (int64_t idx = local_linear; idx < K_BLOCK_M * K_TILE_K;
                                 idx += K_WG_ITEMS)
                            {
                                const Indexing::GridCoord staged =
                                    Indexing::stage_coord(idx, K_BLOCK_M, K_TILE_K, false);
                                const int64_t r = staged.row;
                                const int64_t kk = staged.col;
                                tile_a_rows[idx] =
                                    Detail::load_operand(A, row0 + r, k0 + kk, n, k, a_rows);
                                tile_b_rows[idx] =
                                    Detail::load_operand(B, row0 + r, k0 + kk, n, k, b_rows);
                            }
                            for (int64_t idx = local_linear; idx < K_TILE_K * K_BLOCK_N;
                                 idx += K_WG_ITEMS)
                            {
                                const Indexing::GridCoord staged =
                                    Indexing::stage_coord(idx, K_TILE_K, K_BLOCK_N, false);
                                const int64_t kk = staged.row;
                                const int64_t cc = staged.col;
                                tile_a_cols[idx] = Conj::apply(
                                    Detail::load_operand(A, k0 + kk, col0 + cc, k, n, a_cols));
                                tile_b_cols[idx] = Conj::apply(
                                    Detail::load_operand(B, k0 + kk, col0 + cc, k, n, b_cols));
                            }

                            sycl::group_barrier(item.get_group());

                            // Staged out-of-range elements are zero, so the full tile sums exactly.
                            for (int64_t kk = 0; kk < K_TILE_K; ++kk)
                            {
                                T row_a[K_ITEM_ROWS];
                                T row_b[K_ITEM_ROWS];
                                T col_a[K_ITEM_COLS];
                                T col_b[K_ITEM_COLS];
                                for (int64_t ii = 0; ii < K_ITEM_ROWS; ++ii)
                                {
                                    const int64_t at = Indexing::row_major_offset(
                                        Indexing::block_origin(local_row, K_ITEM_ROWS, ii),
                                        K_TILE_K, kk);
                                    row_a[ii] = tile_a_rows[at];
                                    row_b[ii] = tile_b_rows[at];
                                }
                                for (int64_t jj = 0; jj < K_ITEM_COLS; ++jj)
                                {
                                    const int64_t at = Indexing::row_major_offset(
                                        kk, K_BLOCK_N,
                                        Indexing::block_origin(local_col, K_ITEM_COLS, jj));
                                    col_a[jj] = tile_a_cols[at];
                                    col_b[jj] = tile_b_cols[at];
                                }
                                for (int64_t ii = 0; ii < K_ITEM_ROWS; ++ii)
                                {
                                    for (int64_t jj = 0; jj < K_ITEM_COLS; ++jj)
                                    {
                                        acc_ab[ii][jj] += multiply(W(row_a[ii]), W(col_b[jj]));
                                        acc_ba[ii][jj] += multiply(W(row_b[ii]), W(col_a[jj]));
                                    }
                                }
                            }

                            sycl::group_barrier(item.get_group());
                        }

                        for (int64_t ii = 0; ii < K_ITEM_ROWS; ++ii)
                        {
                            const int64_t global_row =
                                row0 + Indexing::block_origin(local_row, K_ITEM_ROWS, ii);
                            if (global_row >= n)
                                continue;

                            for (int64_t jj = 0; jj < K_ITEM_COLS; ++jj)
                            {
                                const int64_t global_col =
                                    col0 + Indexing::block_origin(local_col, K_ITEM_COLS, jj);
                                if (global_col >= n)
                                    continue;
                                if (Indexing::outside_triangle(upper, global_row, global_col))
                                    continue;

                                const int64_t c_idx = c_access.index(global_row, global_col);
                                const W scaled =
                                    multiply(W(alpha), acc_ab[ii][jj]) +
                                    multiply(Conj::apply(W(alpha)), acc_ba[ii][jj]);

                                // A zero beta must not read the prior value of C.
                                const W updated =
                                    Indexing::blend_with_prior<W, WS>(scaled, beta, C[c_idx]);
                                C[c_idx] = T((global_row == global_col) ? Conj::diagonal(updated)
                                                                        : updated);
                            }
                        }
                    });
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
