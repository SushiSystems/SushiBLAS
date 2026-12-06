/**************************************************************************/
/* element_view.hpp                                                       */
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
 * @file element_view.hpp
 * @brief Declares ElementView, the extents and strides of one operand of an element map, and its typed form.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <type_traits>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Holds the extent and the element stride of each axis of one operand; stride 0 broadcasts its axis.
         * @tparam Rank The number of axes, one to four.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Rank>
        struct ElementView
        {
            static_assert(Rank >= 1 && Rank <= 4, "An element view has one to four axes.");

            std::array<int64_t, Rank> extents{}; /**< Extent of each axis, the first slowest. */
            std::array<int64_t, Rank> strides{}; /**< Elements between neighbours along each axis. */

            /** @brief Returns the number of positions, the product of the extents. */
            [[nodiscard]] constexpr int64_t count() const noexcept
            {
                int64_t total = 1;
                for (std::size_t k = 0; k < Rank; ++k)
                    total *= extents[k];
                return total;
            }

            /** @brief Returns the offset of position @p at from the first element. */
            [[nodiscard]] constexpr int64_t offset(const std::array<int64_t, Rank>& at) const noexcept
            {
                int64_t total = 0;
                for (std::size_t k = 0; k < Rank; ++k)
                    total += at[k] * strides[k];
                return total;
            }
        };

        /** @brief Names how a typed view reaches its elements. */
        enum class ViewLayout : std::uint8_t
        {
            Strided,   /**< Through the strides of its ElementView. */
            Contiguous /**< Rank 1 with unit stride, reached as a plain pointer. */
        };

        /**
         * @brief Holds an ElementView and the address of its first element.
         * @tparam T The element type; const for an operand that is only read.
         * @tparam Layout Contiguous only at rank 1, where it means a unit stride.
         * @see modules/foundation/launch/README.md
         */
        template<typename T, std::size_t Rank, ViewLayout Layout = ViewLayout::Strided>
        struct TypedElementView
        {
            static_assert(Layout == ViewLayout::Strided || Rank == 1,
                          "Only a rank-1 view can be contiguous.");

            T* base = nullptr;        /**< Address of the element at position zero. */
            ElementView<Rank> view{}; /**< Extents and strides. */

            /** @brief Returns the element at @p position. */
            [[nodiscard]] T& at(const std::array<int64_t, Rank>& position) const noexcept
            {
                if constexpr (Layout == ViewLayout::Contiguous)
                    return base[position[0]];
                else
                    return base[view.offset(position)];
            }

            /** @brief Returns a copy of the element at @p position. */
            [[nodiscard]] std::remove_const_t<T> read(const std::array<int64_t, Rank>& position) const noexcept
            {
                return at(position);
            }
        };

        /** @brief Names the typed view of a contiguous rank-1 operand. */
        template<typename T>
        using ContiguousView = TypedElementView<T, 1, ViewLayout::Contiguous>;

        /** @brief Returns the view of @p count contiguous elements starting at @p base. */
        template<typename T>
        [[nodiscard]] constexpr ContiguousView<T> contiguous_view(T* base, int64_t count) noexcept
        {
            return ContiguousView<T>{base, ElementView<1>{{count}, {1}}};
        }

        /** @brief Returns the strided view of @p base with the given extents and strides. */
        template<typename T, std::size_t Rank>
        [[nodiscard]] constexpr TypedElementView<T, Rank> strided_view(
            T* base, const std::array<int64_t, Rank>& extents,
            const std::array<int64_t, Rank>& strides) noexcept
        {
            return TypedElementView<T, Rank>{base, ElementView<Rank>{extents, strides}};
        }
    } // namespace Launch
} // namespace SushiBLAS
