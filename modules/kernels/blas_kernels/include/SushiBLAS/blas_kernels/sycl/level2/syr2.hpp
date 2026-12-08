/**************************************************************************/
/* syr2.hpp                                                               */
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
 * @file syr2.hpp
 * @brief Defines the SYCL kernel of SYR2 and HER2.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/rank_two_term.hpp>
#include <SushiBLAS/blas_kernels/triangle_cells.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/rank_update.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes SYR2 or HER2, A(i, j) += RankTwoTerm, in the triangle uplo names,
             *        over rows of A.
             * @tparam Conj Unconjugated (syr2) or Conjugated (her2, which stores a real diagonal).
             * @pre rows.count > 0 and the rows lie in [0, n).
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event syr2_rows(sycl::queue& queue, Core::Layout layout,
                                                Core::Uplo uplo, int64_t n, T alpha, const T* x,
                                                int64_t incx, const T* y, int64_t incy, T* a,
                                                int64_t lda, RowRange rows,
                                                const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;
                using Term = RankTwoTerm<T, Conj>;

                const TriangleCells cells{layout == Core::Layout::RowMajor,
                                          uplo == Core::Uplo::Upper, n, lda};
                const Term term{alpha, x, incx, y, incy};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Detail::rank_update<W, TriangleCells, Term, Conj>(h, cells, term, a, rows);
                });
            }

            /**
             * @brief Computes SYR2 or HER2, A(i, j) += RankTwoTerm, in the triangle uplo names:
             *        syr2_rows over every row of A.
             * @tparam Conj Unconjugated (syr2) or Conjugated (her2, which stores a real diagonal).
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event syr2(sycl::queue& queue, Core::Layout layout, Core::Uplo uplo,
                             int64_t n, T alpha, const T* x, int64_t incx,
                             const T* y, int64_t incy, T* a, int64_t lda,
                             const std::vector<sycl::event>& deps)
            {
                return syr2_rows<T, Conj>(queue, layout, uplo, n, alpha, x, incx, y, incy, a, lda,
                                          RowRange{0, n}, deps);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
