/**************************************************************************/
/* discrete_uniform_transform.hpp                                         */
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
 * @file discrete_uniform_transform.hpp
 * @brief Defines DiscreteUniformTransform, which draws one integer of a closed range per block.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /**
                 * @brief Draws the integer lo + (a 64-bit draw modulo count) of element @p block.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename T>
                struct DiscreteUniformTransform
                {
                    /** @brief Returns the one integer of element @p block under @p counter. */
                    template<typename Counter>
                    std::array<T, 1> operator()(const Counter& counter, uint64_t block) const
                    {
                        const uint64_t pick = draw_index(counter.seed(), counter.stream(), block, count);
                        return std::array<T, 1>{static_cast<T>(lo + static_cast<int64_t>(pick))};
                    }

                    /** @brief Holds the smallest integer of the range. */
                    int64_t lo;
                    /** @brief Holds how many integers the range holds. */
                    uint64_t count;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
