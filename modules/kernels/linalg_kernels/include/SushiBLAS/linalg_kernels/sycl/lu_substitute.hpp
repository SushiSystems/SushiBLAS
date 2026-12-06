/**************************************************************************/
/* lu_substitute.hpp                                                      */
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
 * @file lu_substitute.hpp
 * @brief Declares lu_substitute, the pivoted forward and backward sweep of one SYCL LU solve.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/arithmetic/no_contraction.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the diagonal steps lu_substitute ends each backward row with. */
            namespace LuDiagonal
            {
                /**
                 * @struct Divide
                 * @brief Ends a backward row by dividing by the diagonal: `x /= d`.
                 */
                struct Divide
                {
                    /** @brief Divides @p x by @p diagonal. */
                    template<typename T>
                    static void apply(T& x, T diagonal) noexcept
                    {
                        x /= diagonal;
                    }
                };

                /**
                 * @struct MultiplyByReciprocal
                 * @brief Ends a backward row by multiplying by the rounded reciprocal: `x *= 1 / d`.
                 */
                struct MultiplyByReciprocal
                {
                    /** @brief Multiplies @p x by `T(1) / diagonal`. */
                    template<typename T>
                    static void apply(T& x, T diagonal) noexcept
                    {
                        const T inverse = T(1) / diagonal;
                        x *= inverse;
                    }
                };
            } // namespace LuDiagonal

            /**
             * @brief Solves L U y = P x in place for one column of @p n values, @p stride apart.
             * @tparam Diagonal LuDiagonal::Divide or LuDiagonal::MultiplyByReciprocal.
             * @param pivots pivots[i] is the row swapped with row i at step i.
             * @note Swaps in ascending i, then the forward and the backward sweep, each element
             *       taking its products in ascending column order; L has a unit diagonal.
             * @see modules/kernels/linalg_kernels/README.md
             */
            template<typename Diagonal, typename T>
            inline void lu_substitute(const T* lu, const std::uint32_t* pivots, T* x, std::size_t n,
                                      std::size_t stride) noexcept
            {
                SB_FP_CONTRACT_OFF
                for (std::size_t i = 0; i < n; ++i)
                    if (pivots[i] != i)
                    {
                        const T held = x[i * stride];
                        x[i * stride] = x[pivots[i] * stride];
                        x[pivots[i] * stride] = held;
                    }
                for (std::size_t i = 1; i < n; ++i)
                    for (std::size_t k = 0; k < i; ++k)
                    {
                        const T product = lu[i * n + k] * x[k * stride];
                        x[i * stride] -= product;
                    }
                for (std::size_t i = n; i-- > 0;)
                {
                    for (std::size_t k = i + 1; k < n; ++k)
                    {
                        const T product = lu[i * n + k] * x[k * stride];
                        x[i * stride] -= product;
                    }
                    Diagonal::apply(x[i * stride], lu[i * n + i]);
                }
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
