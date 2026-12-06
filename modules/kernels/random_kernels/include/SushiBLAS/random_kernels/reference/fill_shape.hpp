/**************************************************************************/
/* fill_shape.hpp                                                         */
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
 * @file fill_shape.hpp
 * @brief Defines how many values one block of a fill yields and how many blocks a count needs.
 * @author Mustafa Garip
 */

#pragma once

#include <tuple>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            namespace Random
            {
                /**
                 * @brief Holds how many values a Transform yields for one block of a Counter.
                 * @see modules/kernels/random_kernels/README.md
                 */
                template<typename Counter, typename Transform>
                inline constexpr std::size_t K_VALUES_PER_BLOCK = std::tuple_size<
                    std::decay_t<std::invoke_result_t<const Transform&, const Counter&, uint64_t>>>::value;

                /** @brief Returns how many blocks of @p values_per_block values cover @p count elements. */
                [[nodiscard]] constexpr std::size_t block_count(std::size_t count,
                                                                std::size_t values_per_block) noexcept
                {
                    return (count + values_per_block - 1) / values_per_block;
                }
            } // namespace Random
        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
