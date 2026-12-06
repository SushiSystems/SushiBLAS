/**************************************************************************/
/* coordinate_split.hpp                                                   */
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
 * @file coordinate_split.hpp
 * @brief Declares split_flat, which turns a flat row-major index into its coordinates.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Splits a flat row-major index, the last axis fastest, into one coordinate per axis.
         * @tparam Rank The number of axes, one to four.
         * @param extents The extent of each axis; every one but the first must be positive.
         * @pre flat lies in `[0, extents[0] * ... * extents[Rank - 1])`.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Rank>
        [[nodiscard]] constexpr std::array<int64_t, Rank> split_flat(
            int64_t flat, const std::array<int64_t, Rank>& extents) noexcept
        {
            static_assert(Rank >= 1 && Rank <= 4, "A flat index splits into one to four axes.");

            std::array<int64_t, Rank> at{};
            int64_t rest = flat;
            for (std::size_t k = Rank - 1; k > 0; --k)
            {
                at[k] = rest % extents[k];
                rest = rest / extents[k];
            }
            at[0] = rest;
            return at;
        }
    } // namespace Launch
} // namespace SushiBLAS
