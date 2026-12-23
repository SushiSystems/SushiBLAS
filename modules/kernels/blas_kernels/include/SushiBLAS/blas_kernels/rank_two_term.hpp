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
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds a rank-two update whose cell (i, j) takes `a + p_i * Conj(y_j) +
         *        q_i * Conj(x_j)` in two fused multiply-adds, p_i = alpha x_i and
         *        q_i = Conj(alpha) y_i formed once a row by row(i).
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

            /**
             * @struct Row
             * @brief Holds the factors of one row i, p = alpha x_i and q = Conj(alpha) y_i, and
             *        updates the cells of that row.
             */
            struct Row
            {
                Accumulator<T> p{};    /**< alpha * x_i. */
                Accumulator<T> q{};    /**< Conj(alpha) * y_i. */
                const T* x = nullptr;  /**< The first vector. */
                int64_t incx = 1;      /**< Distance between consecutive elements of x. */
                const T* y = nullptr;  /**< The second vector. */
                int64_t incy = 1;      /**< Distance between consecutive elements of y. */

                /** @brief Returns a + p * Conj(y_j) + q * Conj(x_j), each product fused in. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Accumulator<T> update(Accumulator<T> a,
                                                                            int64_t j) const
                {
                    using W = Accumulator<T>;
                    const W with_y = Detail::multiply_add(p, Conj::apply(W(y[j * incy])), a);
                    return Detail::multiply_add(q, Conj::apply(W(x[j * incx])), with_y);
                }
            };

            /** @brief Returns the factors of row i. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Row row(int64_t i) const
            {
                using W = Accumulator<T>;
                return Row{multiply(W(alpha), W(x[i * incx])),
                           multiply(Conj::apply(W(alpha)), W(y[i * incy])), x, incx, y, incy};
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
