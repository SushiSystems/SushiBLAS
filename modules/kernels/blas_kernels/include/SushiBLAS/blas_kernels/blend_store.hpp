/**************************************************************************/
/* blend_store.hpp                                                        */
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
 * @file blend_store.hpp
 * @brief Declares BlendStore, the store that writes alpha * sum + beta * y and never reads y when beta is zero.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/blend_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Stores `alpha * sum + beta * prior` into element (row, col) of its target,
         *        rounded once to T, through Indexing::blend_with_prior.
         * @tparam Alpha The type of alpha: T, or its real component.
         * @tparam Beta The type of beta: T, or its real component.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename T, typename Alpha = T, typename Beta = T>
        class BlendStore final
        {
            public:
                /** @brief Binds the scalars and the addressing of the target. */
                BlendStore(Alpha alpha, Beta beta, OperandAccess target) noexcept
                    : alpha_(alpha), beta_(beta), target_(target)
                {

                }

                /** @brief Returns true: a blend writes every block it is given. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr bool
                wants([[maybe_unused]] int64_t row0, [[maybe_unused]] int64_t rows,
                      [[maybe_unused]] int64_t col0,
                      [[maybe_unused]] int64_t cols) const noexcept
                {
                    return true;
                }

                /**
                 * @brief Writes element (row, col) of the target from its sum.
                 * @param c The first element of the target.
                 */
                SUSHIBLAS_ALWAYS_INLINE void operator()(T* c, int64_t row, int64_t col,
                                                       Accumulator<T> sum) const
                {
                    using W = Accumulator<T>;

                    const int64_t c_idx = target_.index(row, col);

                    // A zero beta must not read the target, whose prior value may be uninitialised.
                    c[c_idx] = T(Indexing::blend_with_prior<W, Accumulator<Beta>>(
                        W(multiply(Accumulator<Alpha>(alpha_), sum)), beta_, c[c_idx]));
                }

            private:
                /// @brief The scale of the sum.
                Alpha alpha_;

                /// @brief The scale of the prior value; exactly zero skips reading it.
                Beta beta_;

                /// @brief How element (row, col) of the target is addressed.
                OperandAccess target_;
        };
    } // namespace Kernels
} // namespace SushiBLAS
