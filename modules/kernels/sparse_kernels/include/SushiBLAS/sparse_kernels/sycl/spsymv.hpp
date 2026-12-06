/**************************************************************************/
/* spsymv.hpp                                                             */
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
 * @file spsymv.hpp
 * @brief Defines the SYCL kernel of the symmetric and Hermitian sparse matrix-vector product.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_kernels/blend_store.hpp>

#include <SushiBLAS/sparse_kernels/sparse_kernels_log_category.hpp>
#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/row_block_index.hpp>
#include <SushiBLAS/sparse_kernels/triangle_index.hpp>
#include <SushiBLAS/sparse_kernels/sycl/row_blocks.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Scatters the stored-triangle entries of row i of a symmetric or Hermitian
                 *        A into the partial sums of A x, as scatter_block asks of a RowScatter.
                 * @see kernels/README.md
                 */
                template<typename T, typename Index, typename Conj>
                struct SymmetricRowScatter
                {
                    const T* x;                 /**< The vector x. */
                    int64_t incx;               /**< The stride of x. */
                    const T* values;            /**< The stored values of A. */
                    CsrPattern<Index> pattern;  /**< The structure of A. */
                    bool lower;                 /**< Whether the stored triangle is the lower one. */

                    /** @brief Holds the entries of one row against its element of x. */
                    struct Row
                    {
                        int64_t i;                  /**< The row. */
                        Accumulator<T> xi;          /**< The element of x this row multiplies. */
                        const T* x;                 /**< The vector x. */
                        int64_t incx;               /**< The stride of x. */
                        const T* values;            /**< The stored values of A. */
                        CsrPattern<Index> pattern;  /**< The structure of A. */
                        bool lower;                 /**< Whether the stored triangle is the lower one. */

                        /** @brief Adds entry k and its mirror into the partial sums. */
                        void operator()(Accumulator<T>* partial, int64_t k) const
                        {
                            using W = Accumulator<T>;

                            const int64_t j = pattern.column(k);
                            const W value = W(values[k]);
                            if (j == i)
                            {
                                partial[i] += multiply(Conj::diagonal(value), xi);
                            }
                            else if (Indexing::in_stored_triangle(lower, j, i))
                            {
                                partial[i] += multiply(value, W(x[j * incx]));
                                partial[j] += multiply(Conj::apply(value), xi);
                            }
                        }
                    };

                    /** @brief Returns the entries of row i; the column is 0 for a vector. */
                    [[nodiscard]] Row begin_row(int64_t i, int64_t) const
                    {
                        return Row{i, Accumulator<T>(x[i * incx]), x, incx, values, pattern, lower};
                    }
                };
            } // namespace Detail

            /**
             * @brief Computes y = alpha * A * x + beta * y for an A given by one stored triangle.
             * @tparam Conj Unconjugated for a symmetric A, Conjugated for a Hermitian one.
             * @param uplo The triangle of pattern that is read; entries of the other are skipped.
             * @param partials blocks * rows elements of device scratch.
             * @param blocks The value scatter_blocks returned for rows outputs.
             * @see kernels/README.md
             */
            template<typename T, typename Index, typename Conj = Unconjugated>
            [[nodiscard]] Device::SubmittedEvents spsymv(sycl::queue& queue, Core::Uplo uplo,
                                             CsrPattern<Index> pattern, const T* values, T alpha,
                                             const T* x, int64_t incx, T beta, T* y, int64_t incy,
                                             Accumulator<T>* partials, std::size_t blocks,
                                             const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                SB_ASSERT(K_SPARSE_KERNELS_LOG_CATEGORY, pattern.rows == 0 || (partials != nullptr && blocks > 0),
                          "A symmetric spmv needs the partial sums its caller sized");

                const int64_t n = pattern.rows;
                const int64_t used_blocks = static_cast<int64_t>(std::max<std::size_t>(blocks, 1));

                // Block b alone writes partials[b * n, (b + 1) * n).
                const sycl::event scattered = Detail::launch_scatter<W>(
                    queue, deps, pattern, used_blocks, n, 1, partials,
                    Detail::SymmetricRowScatter<T, Index, Conj>{x, incx, values, pattern,
                                                                uplo == Core::Uplo::Lower});

                const BlendStore<T> store{alpha, beta, OperandAccess{incy, 0, false}};
                Device::SubmittedEvents submitted{std::vector<sycl::event>{scattered}};
                submitted.append(Detail::fold_blocks<T>(queue, scattered, n, 1, used_blocks,
                                                        partials, store, y));
                return submitted;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
