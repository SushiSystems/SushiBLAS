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
 * @brief Defines the reference kernel of SYR2 and HER2.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas_kernels/rank_update_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            namespace Detail
            {
                /** @brief Returns the SYR2 term alpha * (x_i * y_j + y_i * x_j). */
                template<typename W>
                [[nodiscard]] inline W rank2_term(Unconjugated, W alpha, W xi, W yj, W yi, W xj)
                {
                    return alpha * (xi * yj + yi * xj);
                }

                /** @brief Returns the HER2 term, which conjugates y_j, x_j and the second alpha. */
                template<typename W>
                [[nodiscard]] inline W rank2_term(Conjugated, W alpha, W xi, W yj, W yi, W xj)
                {
                    return alpha * xi * Conjugated::apply(yj) +
                           Conjugated::apply(alpha) * yi * Conjugated::apply(xj);
                }
            } // namespace Detail

            /**
             * @brief Computes SYR2 or HER2, A(i, j) += rank2_term, in the triangle uplo names.
             * @tparam Conj Unconjugated (syr2) or Conjugated (her2, which stores a real diagonal).
             */
            template<typename T, typename Conj = Unconjugated>
            void syr2(Core::Layout layout, Core::Uplo uplo, int64_t n,
                      T alpha, const T* x, int64_t incx,
                      const T* y, int64_t incy,
                      T* a, int64_t lda)
            {
                using W = Accumulator<T>;

                auto A_ref = [&](int64_t r, int64_t c) -> T&
                {
                    return a[Indexing::layout_offset(layout == Core::Layout::RowMajor, r, c, lda)];
                };
                const bool upper = (uplo == Core::Uplo::Upper);

                for (int64_t i = 0; i < n; ++i)
                {
                    int64_t jstart = upper ? i : 0;
                    int64_t jend = upper ? n : i + 1;
                    for (int64_t j = jstart; j < jend; ++j)
                    {
                        const W term = Detail::rank2_term(Conj{}, W(alpha),
                                                          W(x[i * incx]), W(y[j * incy]),
                                                          W(y[i * incy]), W(x[j * incx]));
                        const W updated = W(A_ref(i, j)) + term;
                        A_ref(i, j) = T((i == j) ? Conj::diagonal(updated) : updated);
                    }
                }
            }

        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
