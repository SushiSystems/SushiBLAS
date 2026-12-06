/**************************************************************************/
/* rank_two_term.hpp                                                      */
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
 * @file rank_two_term.hpp
 * @brief Declares RankTwoTerm, the per-element term of SYR2, SPR2, HER2 and HPR2.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns `alpha * (x_i * y_j + y_i * x_j)` under Unconjugated, and
         *        `alpha * x_i * conj(y_j) + conj(alpha) * y_i * conj(x_j)` under Conjugated.
         * @tparam Conj Unconjugated for syr2 and spr2, Conjugated for her2 and hpr2.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename T, typename Conj>
        struct RankTwoTerm
        {
            T alpha{};             /**< The scale of the update. */
            const T* x = nullptr;  /**< The first vector. */
            int64_t incx = 1;      /**< Distance between consecutive elements of x. */
            const T* y = nullptr;  /**< The second vector. */
            int64_t incy = 1;      /**< Distance between consecutive elements of y. */

            /** @brief Returns the term of element (i, j). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Accumulator<T> operator()(int64_t i,
                                                                            int64_t j) const
            {
                using W = Accumulator<T>;
                return combine(Conj{}, W(alpha), W(x[i * incx]), W(y[j * incy]), W(y[i * incy]),
                               W(x[j * incx]));
            }

            /** @brief Returns the symmetric term alpha * (x_i * y_j + y_i * x_j). */
            template<typename W>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static W combine(Unconjugated, W a, W xi, W yj,
                                                                   W yi, W xj)
            {
                return multiply(a, multiply(xi, yj) + multiply(yi, xj));
            }

            /** @brief Returns the Hermitian term, which conjugates y_j, x_j and the second alpha. */
            template<typename W>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static W combine(Conjugated, W a, W xi, W yj,
                                                                   W yi, W xj)
            {
                return multiply(multiply(a, xi), Conjugated::apply(yj)) +
                       multiply(multiply(Conjugated::apply(a), yi), Conjugated::apply(xj));
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
