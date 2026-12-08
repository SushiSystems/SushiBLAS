/**************************************************************************/
/* syr.hpp                                                                */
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
 * @file syr.hpp
 * @brief Defines the SYCL kernel of SYR and HER.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/rank_one_term.hpp>
#include <SushiBLAS/blas_kernels/triangle_cells.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/rank_update.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes SYR or HER, A += alpha * x * Conj(x)^T, in the triangle uplo names,
             *        over rows of A.
             * @tparam Conj Unconjugated (syr) or Conjugated (her, which stores a real diagonal).
             * @tparam Scalar The type of alpha: T for syr, the real component type of T for her.
             * @pre rows.count > 0 and the rows lie in [0, n).
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            [[nodiscard]] sycl::event syr_rows(sycl::queue& queue, Core::Layout layout,
                                               Core::Uplo uplo, int64_t n, Scalar alpha,
                                               const T* x, int64_t incx, T* a, int64_t lda,
                                               RowRange rows, const std::vector<sycl::event>& deps)
            {
                static_assert(std::is_same_v<Scalar, T> || std::is_same_v<Scalar, RealType<T>>,
                              "alpha is a T for SYR and the real component type of T for HER.");

                using W = Accumulator<T>;
                using Term = RankOneTerm<T, Conj, Scalar>;

                const TriangleCells cells{layout == Core::Layout::RowMajor,
                                          uplo == Core::Uplo::Upper, n, lda};
                const Term term{alpha, x, incx, x, incx};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Detail::rank_update<W, TriangleCells, Term, Conj>(h, cells, term, a, rows);
                });
            }

            /**
             * @brief Computes SYR or HER, A += alpha * x * Conj(x)^T, in the triangle uplo names:
             *        syr_rows over every row of A.
             * @tparam Conj Unconjugated (syr) or Conjugated (her, which stores a real diagonal).
             * @tparam Scalar The type of alpha: T for syr, the real component type of T for her.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated, typename Scalar = T>
            [[nodiscard]] sycl::event syr(sycl::queue& queue, Core::Layout layout, Core::Uplo uplo,
                            int64_t n, Scalar alpha, const T* x, int64_t incx,
                            T* a, int64_t lda, const std::vector<sycl::event>& deps)
            {
                return syr_rows<T, Conj, Scalar>(queue, layout, uplo, n, alpha, x, incx, a, lda,
                                                 RowRange{0, n}, deps);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
