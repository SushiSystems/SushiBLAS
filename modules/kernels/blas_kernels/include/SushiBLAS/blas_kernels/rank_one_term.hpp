/**************************************************************************/
/* rank_one_term.hpp                                                      */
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
 * @file rank_one_term.hpp
 * @brief Declares RankOneTerm, the per-element term alpha * x_i * Conj(y_j) of GER, SYR and SPR.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns `(alpha * x_i) * Conj::apply(y_j)` in Accumulator<T>; SYR and SPR pass
         *        x as y.
         * @tparam Conj Unconjugated for ger, syr and spr; Conjugated for gerc, her and hpr.
         * @tparam Scalar The type of alpha: T, or its real component for her and hpr.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename T, typename Conj, typename Scalar = T>
        struct RankOneTerm
        {
            Scalar alpha{};        /**< The scale of the update. */
            const T* x = nullptr;  /**< The vector indexed by the row. */
            int64_t incx = 1;      /**< Distance between consecutive elements of x. */
            const T* y = nullptr;  /**< The vector indexed by the column. */
            int64_t incy = 1;      /**< Distance between consecutive elements of y. */

            /** @brief Returns the term of element (i, j). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Accumulator<T> operator()(int64_t i,
                                                                            int64_t j) const
            {
                using W = Accumulator<T>;
                using WS = Accumulator<Scalar>;
                return multiply(multiply(WS(alpha), W(x[i * incx])), Conj::apply(W(y[j * incy])));
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
