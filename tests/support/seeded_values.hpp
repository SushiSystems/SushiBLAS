/**************************************************************************/
/* seeded_values.hpp                                                      */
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
 * @file seeded_values.hpp
 * @brief Declares seeded_values, the one generator of fixed pseudo-random test inputs.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Returns count fixed pseudo-random values in [-1, 1): the same ones for a seed on
         *        every machine, since each is a 24-bit integer that T holds exactly.
         * @tparam T float or double.
         */
        template<typename T>
        [[nodiscard]] std::vector<T> seeded_values(std::size_t count, std::uint32_t seed)
        {
            static_assert(std::is_same_v<T, float> || std::is_same_v<T, double>,
                          "seeded_values draws float or double");

            std::vector<T> out(count);
            std::uint32_t state = seed * 2654435761u + 1u;
            for (T& value : out)
            {
                state = state * 1664525u + 1013904223u;
                value = static_cast<T>(state >> 8) / static_cast<T>(1u << 24) * T(2) - T(1);
            }
            return out;
        }
    } // namespace Test
} // namespace SushiBLAS
