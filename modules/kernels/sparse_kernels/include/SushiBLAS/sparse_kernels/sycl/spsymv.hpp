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
                const bool lower = (uplo == Core::Uplo::Lower);
                const int64_t used_blocks = static_cast<int64_t>(std::max<std::size_t>(blocks, 1));

                // Block b alone writes partials[b * n, (b + 1) * n).
                const sycl::event scattered = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.parallel_for(sycl::range<1>(static_cast<std::size_t>(used_blocks)),
                                   [=](sycl::id<1> id)
                    {
                        const int64_t block = static_cast<int64_t>(id[0]);
                        W* partial = partials + Indexing::partial_index(block, n, 0);

                        for (int64_t j = 0; j < n; ++j)
                            partial[j] = W(0);

                        const int64_t first = Indexing::block_first_row(pattern, block, used_blocks);
                        const int64_t last = Indexing::block_end_row(pattern, block, used_blocks);
                        for (int64_t i = first; i < last; ++i)
                        {
                            const W xi = W(x[i * incx]);
                            for (int64_t k = pattern.row_begin(i); k < pattern.row_end(i); ++k)
                            {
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
                        }
                    });
                });

                Device::SubmittedEvents submitted{std::vector<sycl::event>{scattered}};
                submitted.append(Detail::fold_blocks<T>(queue, scattered, n, used_blocks, partials,
                                                        alpha, beta, y, incy));
                return submitted;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
