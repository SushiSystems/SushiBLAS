/**************************************************************************/
/* scaled_opening.hpp                                                     */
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
 * @file scaled_opening.hpp
 * @brief Defines ScaledOpening, the opening that reads an untouched unknown as alpha * b.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Opens the solve on its first pass: an unknown not yet touched reads alpha * b.
             * @see kernels/README.md
             */
            template<typename T>
            struct ScaledOpening
            {
                static constexpr bool K_LAUNCHES = false; /**< Opens inside the first pass. */

                T alpha{}; /**< The scale of the right-hand side. */

                /** @brief Returns the running value of an unknown before a pass touches it. */
                [[nodiscard]] Accumulator<T> running(const T* b, const RunningSolution<T>& x,
                                                     int64_t index, bool opens) const noexcept
                {
                    using W = Accumulator<T>;
                    return opens ? multiply(W(alpha), W(b[index])) : x.get(index);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
