/**************************************************************************/
/* spmm.hpp                                                               */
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
 * @file spmm.hpp
 * @brief Defines the SYCL kernel of the product of a sparse matrix and a dense matrix.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_kernels/blend_store.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>

#include <SushiBLAS/sparse_kernels/sparse_kernels_log_category.hpp>
#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/csr_row_fold.hpp>
#include <SushiBLAS/sparse_kernels/rhs_index.hpp>
#include <SushiBLAS/sparse_kernels/sycl/row_blocks.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_gather.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Scatters the entries of row i of A into the partial sums of column r of
                 *        A^T B, as scatter_block asks of a RowScatter.
                 * @see kernels/README.md
                 */
                template<typename T, typename Index>
                struct TransposedMatrixScatter
                {
                    const T* b;                 /**< The dense matrix B. */
                    OperandAccess at_b;         /**< Where element (row, column) of B sits. */
                    const T* values;            /**< The stored values of A. */
                    CsrPattern<Index> pattern;  /**< The structure of A. */
                    bool conjugated;            /**< Whether the values are conjugated. */

                    /** @brief Holds the entries of one row against its element of one column of B. */
                    struct Row
                    {
                        Accumulator<T> bi;          /**< The element of B this row multiplies. */
                        const T* values;            /**< The stored values of A. */
                        CsrPattern<Index> pattern;  /**< The structure of A. */
                        bool conjugated;            /**< Whether the values are conjugated. */

                        /** @brief Adds entry k into the partial sum of its column. */
                        void operator()(Accumulator<T>* partial, int64_t k) const
                        {
                            using W = Accumulator<T>;

                            partial[pattern.column(k)] +=
                                multiply(W(conjugate_if(conjugated, values[k])), bi);
                        }
                    };

                    /** @brief Returns the entries of row i against column `column` of B. */
                    [[nodiscard]] Row begin_row(int64_t i, int64_t column) const
                    {
                        return Row{Accumulator<T>(b[at_b.index(i, column)]), values, pattern,
                                   conjugated};
                    }
                };
            } // namespace Detail

            /**
             * @brief Computes rows [rows.first, rows.first + rows.count) of C = alpha * A * B + beta * C
             *        for a CSR matrix A and dense B, C and returns the event unwaited; no other row of C is touched.
             * @param beta Exactly zero skips reading C.
             * @pre rows lies inside [0, pattern.rows); C overlaps neither B nor the arrays of A.
             * @see modules/kernels/sparse_kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event csr_spmm_rows(sycl::queue& queue, Core::Layout layout,
                                                CsrPattern<Index> pattern, const T* values,
                                                int64_t nrhs, T alpha, const T* b, int64_t ldb,
                                                T beta, T* c, int64_t ldc, RowRange rows,
                                                const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const OperandAccess at_b = operand_access(layout, Core::Transpose::NoTrans, ldb);
                const BlendStore<T> store{alpha, beta,
                                          operand_access(layout, Core::Transpose::NoTrans, ldc)};

                if constexpr (Launch::K_VECTOR_WIDTH<T> > 1)
                {
                    constexpr int V = Launch::K_VECTOR_WIDTH<T>;
                    const Device::Profile& profile = Device::profile_for(queue);
                    if (layout == Core::Layout::RowMajor &&
                        Device::vector_width(profile, sizeof(T)) > 1 &&
                        rows.count > 0 && nrhs >= V && (ldb % V) == 0 && (ldc % V) == 0 &&
                        Launch::is_vector_aligned(b) && Launch::is_vector_aligned(c))
                    {
                        const int64_t vec_cols = nrhs / V;
                        const int64_t tail_start = vec_cols * V;
                        const int64_t steps_per_row = vec_cols + (tail_start < nrhs ? 1 : 0);
                        const Launch::FastDivisor64 step_div(
                            static_cast<std::uint64_t>(steps_per_row));

                        return queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            Launch::indexed(h, queue,
                                            static_cast<std::size_t>(rows.count * steps_per_row),
                                            [=](std::size_t flat)
                            {
                                const Launch::DivMod64 dm =
                                    step_div.divmod(static_cast<std::uint64_t>(flat));
                                const int64_t row = rows.first + static_cast<int64_t>(dm.quotient);
                                const int64_t step = static_cast<int64_t>(dm.remainder);
                                const int64_t begin = pattern.row_begin(row);
                                const int64_t end = pattern.row_end(row);

                                if (step < vec_cols)
                                {
                                    W acc[V];
                                    for (int lane = 0; lane < V; ++lane)
                                        acc[lane] = W(0);

                                    const std::size_t vcol = static_cast<std::size_t>(step);
                                    for (int64_t k = begin; k < end; ++k)
                                    {
                                        const W aval = W(values[k]);
                                        const sycl::vec<T, V> bvec = Launch::Detail::load_wide<T, V>(
                                            b + pattern.column(k) * ldb, vcol);
                                        for (int lane = 0; lane < V; ++lane)
                                            acc[lane] += multiply(aval, W(bvec[lane]));
                                    }

                                    const int64_t col0 = step * V;
                                    for (int lane = 0; lane < V; ++lane)
                                        store(c, row, col0 + lane, acc[lane]);
                                    return;
                                }

                                for (int64_t col = tail_start; col < nrhs; ++col)
                                {
                                    const W sum = csr_row_fold<T>(pattern, row, [=](int64_t k)
                                    {
                                        return multiply(W(values[k]),
                                                        W(b[at_b.index(pattern.column(k), col)]));
                                    });
                                    store(c, row, col, sum);
                                }
                            });
                        });
                    }
                }

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::indexed(h, queue, static_cast<std::size_t>(rows.count * nrhs),
                                    [=](std::size_t index)
                    {
                        const Indexing::RhsCoord at =
                            Indexing::rhs_coord(static_cast<int64_t>(index), nrhs);
                        const int64_t row = rows.first + at.row;

                        const W sum = csr_row_fold<T>(pattern, row, [=](int64_t k)
                        {
                            return multiply(W(values[k]),
                                            W(b[at_b.index(pattern.column(k), at.rhs)]));
                        });
                        store(c, row, at.rhs, sum);
                    });
                });
            }

            /**
             * @brief Computes C = alpha * op(A) * B + beta * C for a CSR matrix A and dense B, C; a beta of exactly zero skips reading C.
             * @param partials blocks * cols * nrhs elements of device scratch for a transposed product; never read otherwise.
             * @param blocks The value scatter_blocks returned for cols * nrhs outputs.
             * @pre C overlaps neither B nor the arrays of A.
             * @note A transposed result may differ in the last bits from a row-by-row sum.
             * @see kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] Device::SubmittedEvents spmm(sycl::queue& queue, Core::Layout layout,
                                                       Core::Transpose trans,
                                                       CsrPattern<Index> pattern, const T* values,
                                                       int64_t nrhs, T alpha, const T* b,
                                                       int64_t ldb, T beta, T* c, int64_t ldc,
                                                       Accumulator<T>* partials,
                                                       std::size_t blocks,
                                                       const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const OperandAccess at_b = operand_access(layout, Core::Transpose::NoTrans, ldb);
                const OperandAccess at_c = operand_access(layout, Core::Transpose::NoTrans, ldc);
                const BlendStore<T> store{alpha, beta, at_c};

                if (!Core::is_transposed(trans))
                    return csr_spmm_rows<T, Index>(queue, layout, pattern, values, nrhs, alpha, b, ldb,
                                               beta, c, ldc, RowRange{0, pattern.rows}, deps);

                SB_ASSERT(K_SPARSE_KERNELS_LOG_CATEGORY,
                          pattern.cols == 0 || nrhs == 0 || (partials != nullptr && blocks > 0),
                          "A transposed spmm needs the partial sums its caller sized");

                const int64_t outputs = pattern.cols;
                const int64_t used_blocks = static_cast<int64_t>(std::max<std::size_t>(blocks, 1));

                // Block b and column r alone write one slice of partials.
                const sycl::event scattered = Detail::launch_scatter<W>(
                    queue, deps, pattern, used_blocks, outputs, nrhs, partials,
                    Detail::TransposedMatrixScatter<T, Index>{b, at_b, values, pattern,
                                                              Core::is_conjugated(trans)});

                Device::SubmittedEvents submitted{std::vector<sycl::event>{scattered}};
                submitted.append(Detail::fold_blocks<T>(queue, scattered, outputs, nrhs,
                                                        used_blocks, partials, store, c));
                return submitted;
            }

            /**
             * @brief Computes C = alpha * op(A) * B + beta * C for a transposed op(A) over a
             *        column view of A built in @p scratch: one item an element of C, its column
             *        of A summed by ascending row, as the serial transposed product adds them.
             * @param scratch layout.bytes device bytes.
             * @pre op(A) is transposed; layout is csc_view_layout of A, with bytes above zero.
             * @see docs/design/PUBLIC_SEAM/DOMAIN_KERNELS.md
             */
            template<typename T, typename Index>
            [[nodiscard]] Device::SubmittedEvents spmm_by_columns(
                sycl::queue& queue, Core::Layout layout, Core::Transpose trans,
                CsrPattern<Index> pattern, const T* values, int64_t nrhs, T alpha, const T* b,
                int64_t ldb, T beta, T* c, int64_t ldc, void* scratch,
                const CscViewLayout& view_layout, const std::vector<sycl::event>& deps)
            {
                Device::SubmittedEvents submitted;
                const CscView<T> view =
                    build_csc_view<T, Index>(queue, pattern, values, scratch, view_layout, deps,
                                             submitted);
                const CscGatherOperands<T, BlendStore<T>> operands{
                    nrhs,
                    b,
                    operand_access(layout, Core::Transpose::NoTrans, ldb),
                    Core::is_conjugated(trans),
                    layout == Core::Layout::RowMajor,
                    BlendStore<T>{alpha, beta,
                                  operand_access(layout, Core::Transpose::NoTrans, ldc)},
                    c};
                submitted.append(gather_columns(queue, view, operands, submitted.events().back()));
                return submitted;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
