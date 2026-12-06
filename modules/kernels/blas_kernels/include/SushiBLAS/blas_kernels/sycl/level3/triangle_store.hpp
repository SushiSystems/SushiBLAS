/**************************************************************************/
/* triangle_store.hpp                                                     */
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
 * @file triangle_store.hpp
 * @brief Declares TriangleStore, the store that writes one triangle of C for SYRK, HERK, SYR2K and HER2K.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/blend_index.hpp>
#include <SushiBLAS/blas_kernels/rank_update_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Stores `Diagonal(alpha * sum + beta * C)` on one triangle of C, the diagonal
                 *        policy applied to the diagonal only.
                 * @tparam Diagonal Unconjugated keeps the diagonal; Conjugated keeps its real part.
                 * @tparam Alpha The type of alpha: T, or its real component for HERK.
                 * @tparam Beta The type of beta: T, or its real component for HERK and HER2K.
                 * @see modules/kernels/blas_kernels/README.md
                 */
                template<typename T, typename Diagonal, typename Alpha, typename Beta>
                class TriangleStore final
                {
                    public:
                        /** @brief Binds the triangle, the scalars and the addressing of C. */
                        TriangleStore(bool upper, Alpha alpha, Beta beta,
                                      OperandAccess c_access) noexcept
                            : upper_(upper), alpha_(alpha), beta_(beta), c_access_(c_access)
                        {

                        }

                        /** @brief Returns whether a macro-block holds part of the triangle. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE bool wants(int64_t row0, int64_t rows,
                                                                     int64_t col0,
                                                                     int64_t cols) const noexcept
                        {
                            return Indexing::block_touches_triangle(upper_, row0, rows, col0, cols);
                        }

                        /**
                         * @brief Writes element (row, col) of one matrix if the triangle holds it.
                         * @param c The first element of the matrix.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void operator()(T* c, int64_t row, int64_t col,
                                                               Accumulator<T> sum) const
                        {
                            using W = Accumulator<T>;

                            if (Indexing::outside_triangle(upper_, row, col))
                                return;

                            const int64_t c_idx = c_access_.index(row, col);

                            // A zero beta must not read C, whose prior value may be uninitialised.
                            const W updated = Indexing::blend_with_prior<W, Accumulator<Beta>>(
                                W(multiply(Accumulator<Alpha>(alpha_), sum)), beta_, c[c_idx]);

                            c[c_idx] = T((row == col) ? Diagonal::diagonal(updated) : updated);
                        }

                    private:
                        /// @brief Whether the upper triangle is the one stored.
                        bool upper_;

                        /// @brief The scale of the product.
                        Alpha alpha_;

                        /// @brief The scale of the prior C; exactly zero skips reading it.
                        Beta beta_;

                        /// @brief How element (row, col) of C is addressed.
                        OperandAccess c_access_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
