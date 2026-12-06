/**************************************************************************/
/* subtract_store.hpp                                                     */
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
 * @file subtract_store.hpp
 * @brief Declares SubtractStore, the store that writes prior - sum, rounded once to T.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Stores `prior - sum` into element (row, col) of its target, the prior widened
         *        to Accumulator<T> and the result rounded once to T.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename T>
        class SubtractStore final
        {
            public:
                /** @brief Binds the addressing of the target. */
                explicit SubtractStore(OperandAccess target) noexcept
                    : target_(target)
                {

                }

                /** @brief Returns true: a subtraction writes every block it is given. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr bool
                wants([[maybe_unused]] int64_t row0, [[maybe_unused]] int64_t rows,
                      [[maybe_unused]] int64_t col0,
                      [[maybe_unused]] int64_t cols) const noexcept
                {
                    return true;
                }

                /**
                 * @brief Writes element (row, col) of the target less its sum.
                 * @param c The first element of the target.
                 */
                SUSHIBLAS_ALWAYS_INLINE void operator()(T* c, int64_t row, int64_t col,
                                                       Accumulator<T> sum) const
                {
                    using W = Accumulator<T>;

                    const int64_t c_idx = target_.index(row, col);
                    c[c_idx] = T(W(c[c_idx]) - sum);
                }

            private:
                /// @brief How element (row, col) of the target is addressed.
                OperandAccess target_;
        };
    } // namespace Kernels
} // namespace SushiBLAS
