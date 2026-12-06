/**************************************************************************/
/* indexed_view.hpp                                                       */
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
 * @file indexed_view.hpp
 * @brief Declares IndexedView and IndexMatchView, the rank-2 map sources that read one coordinate from an index tensor.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/element_view.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Reads `source[at with axis Axis replaced by index[at[0]]]`, or zero when that index is outside the axis.
         * @tparam Axis The axis of the source the index selects along, 0 or 1.
         * @see modules/foundation/launch/README.md
         */
        template<typename T, typename Index, std::size_t Axis>
        struct IndexedView
        {
            static_assert(Axis < 2, "An indexed view selects along axis 0 or 1.");

            const T* base = nullptr;    /**< Address of the source's first element. */
            ElementView<2> source{};    /**< Extents and strides of the source. */
            const Index* index = nullptr; /**< Address of the index tensor's first element. */
            int64_t index_stride = 0;   /**< Elements between consecutive entries of the index. */

            /** @brief Returns the selected element, or `T(0)` for an index outside `[0, extents[Axis])`. */
            [[nodiscard]] T read(const std::array<int64_t, 2>& at) const noexcept
            {
                const int64_t selected = static_cast<int64_t>(index[at[0] * index_stride]);
                if (selected < 0 || selected >= source.extents[Axis])
                    return T(0);

                std::array<int64_t, 2> position = at;
                position[Axis] = selected;
                return base[source.offset(position)];
            }

            /** @brief Returns the element of row `at[0]` the index selects, or `T(0)` outside axis 1; Axis 1 only. */
            [[nodiscard]] T read(const std::array<int64_t, 1>& at) const noexcept
            {
                static_assert(Axis == 1, "Only a column selection reads at a rank-1 position.");
                return read(std::array<int64_t, 2>{at[0], int64_t{0}});
            }
        };

        /**
         * @brief Reads whether coordinate Axis of a position equals `index[at[0]]`.
         * @tparam Axis The axis compared with the index, 0 or 1.
         * @see modules/foundation/launch/README.md
         */
        template<typename Index, std::size_t Axis>
        struct IndexMatchView
        {
            static_assert(Axis < 2, "An index match compares axis 0 or 1.");

            const Index* index = nullptr; /**< Address of the index tensor's first element. */
            int64_t index_stride = 0;     /**< Elements between consecutive entries of the index. */

            /** @brief Returns whether `at[Axis]` is the position the index names for row `at[0]`. */
            [[nodiscard]] bool read(const std::array<int64_t, 2>& at) const noexcept
            {
                return at[Axis] == static_cast<int64_t>(index[at[0] * index_stride]);
            }
        };
    } // namespace Launch
} // namespace SushiBLAS
