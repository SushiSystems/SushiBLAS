/**************************************************************************/
/* ger.hpp                                                                */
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
 * @file ger.hpp
 * @brief Defines the SYCL kernel of GER, GERU and GERC.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/full_cells.hpp>
#include <SushiBLAS/blas_kernels/rank_one_term.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/rank_update.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes GER, A += alpha * x * Conj(y)^T, over rows of A, one work-item per
             *        element, neighbouring work-items on neighbouring elements.
             * @tparam Conj Unconjugated for ger and geru, Conjugated for gerc.
             * @pre rows.count > 0 and the rows lie in [0, m).
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event ger_rows(sycl::queue& queue, Core::Layout layout,
                                               int64_t m, int64_t n, T alpha,
                                               const T* x, int64_t incx, const T* y, int64_t incy,
                                               T* a, int64_t lda, RowRange rows,
                                               const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const FullCells cells{layout == Core::Layout::RowMajor, m, n, lda};
                const RankOneTerm<T, Conj> term{alpha, x, incx, y, incy};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Detail::rank_update<W, FullCells, RankOneTerm<T, Conj>, Unconjugated>(
                        h, cells, term, a, rows);
                });
            }

            /**
             * @brief Computes GER, A += alpha * x * Conj(y)^T: ger_rows over every row of A.
             * @tparam Conj Unconjugated for ger and geru, Conjugated for gerc.
             * @see kernels/README.md
             */
            template<typename T, typename Conj = Unconjugated>
            [[nodiscard]] sycl::event ger(sycl::queue& queue, Core::Layout layout,
                            int64_t m, int64_t n, T alpha,
                            const T* x, int64_t incx, const T* y, int64_t incy,
                            T* a, int64_t lda, const std::vector<sycl::event>& deps)
            {
                return ger_rows<T, Conj>(queue, layout, m, n, alpha, x, incx, y, incy, a, lda,
                                         RowRange{0, m}, deps);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
