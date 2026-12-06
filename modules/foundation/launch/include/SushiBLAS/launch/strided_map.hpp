/**************************************************************************/
/* strided_map.hpp                                                        */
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
 * @file strided_map.hpp
 * @brief Declares for_each_coordinate, strided_map and strided_zip_inplace, the map paths every element map over views launches through.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/coordinate_split.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /** @brief Names the launch a map over coordinates takes. */
        enum class CoordinateLaunch : std::uint8_t
        {
            Planned, /**< One item per flat index through indexed, which splits it into coordinates. */
            Flat2D   /**< Rank 2 only: flat_indexed_2d, which hands each item its two coordinates. */
        };

        /**
         * @brief Launches `op(at)` once for each position of a row-major grid, in the launch Shape names.
         * @tparam Shape Flat2D needs Rank 2 and both extents above zero.
         * @param extents The extent of each axis; every one but the first must be positive.
         * @param op Callable `(const std::array<int64_t, Rank>& at) -> void` under the device-kernel constraints of map.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Rank, CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func>
        inline void for_each_coordinate(sycl::handler& h, const sycl::queue& q,
                                        const std::array<int64_t, Rank>& extents, Func op)
        {
            static_assert(Shape == CoordinateLaunch::Planned || Rank == 2,
                          "Only a rank-2 grid launches as a flat range<2>.");

            const std::array<int64_t, Rank> grid = extents;

            if constexpr (Shape == CoordinateLaunch::Flat2D)
            {
                flat_indexed_2d(h, static_cast<std::size_t>(grid[0]),
                                static_cast<std::size_t>(grid[1]),
                                [=](std::size_t i0, std::size_t i1)
                {
                    SUSHIBLAS_INLINE_CALL op(std::array<int64_t, 2>{static_cast<int64_t>(i0),
                                                                    static_cast<int64_t>(i1)});
                });
            }
            else
            {
                int64_t total = 1;
                for (std::size_t k = 0; k < Rank; ++k)
                    total *= grid[k];

                indexed(h, q, static_cast<std::size_t>(total), [=](std::size_t flat)
                {
                    SUSHIBLAS_INLINE_CALL op(split_flat<Rank>(static_cast<int64_t>(flat), grid));
                });
            }
        }

        /**
         * @brief Launches `out[at] = op(sources.read(at)...)` for each position of out's view, in the launch Shape names.
         * @param sources Each has `read(const std::array<int64_t, Rank>&)`; a TypedElementView or an IndexedView.
         * @param out May alias a source at the same position only.
         * @see modules/foundation/launch/README.md
         */
        template<CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func, typename T,
                 std::size_t Rank, typename... Sources>
        inline void strided_map(sycl::handler& h, const sycl::queue& q,
                                const TypedElementView<T, Rank>& out, Func op,
                                const Sources&... sources)
        {
            const TypedElementView<T, Rank> target = out;
            for_each_coordinate<Rank, Shape>(h, q, target.view.extents,
                [=](const std::array<int64_t, Rank>& at)
                {
                    SUSHIBLAS_INLINE_CALL target.at(at) = op(sources.read(at)...);
                });
        }

        /**
         * @brief Launches `out[i] = op(ins[i]...)` over contiguous rank-1 views through map, a plain
         *        pointer loop with its wide path and no stride multiply.
         * @param out May alias an input at the same index only.
         * @see modules/foundation/launch/README.md
         */
        template<typename Func, typename T, typename... Ins>
        inline void strided_map(sycl::handler& h, const sycl::queue& q, const ContiguousView<T>& out,
                                Func op, const ContiguousView<Ins>&... ins)
        {
            static_assert(sizeof...(Ins) >= 1, "An element map needs at least one input view.");
            static_assert((std::is_same_v<std::remove_const_t<Ins>, T> && ...),
                          "Every contiguous operand of an element map shares one element type.");

            const std::size_t n = static_cast<std::size_t>(out.view.extents[0]);
            map(h, q, n, vector_aligned(out.base, ins.base...), std::move(op), out.base,
                static_cast<const T*>(ins.base)...);
        }

        /**
         * @brief Launches `op(first[at], rest[at]...)` for each position of first's view, every operand writable.
         * @param op Callable `(T&...) -> void` under the device-kernel constraints of map.
         * @param rest Views with first's extents; no two operands overlap.
         * @see modules/foundation/launch/README.md
         */
        template<CoordinateLaunch Shape = CoordinateLaunch::Planned, typename Func, typename T,
                 std::size_t Rank, typename... Rest>
        inline void strided_zip_inplace(sycl::handler& h, const sycl::queue& q, Func op,
                                        const TypedElementView<T, Rank>& first,
                                        const Rest&... rest)
        {
            const TypedElementView<T, Rank> lead = first;
            for_each_coordinate<Rank, Shape>(h, q, lead.view.extents,
                [=](const std::array<int64_t, Rank>& at)
                {
                    SUSHIBLAS_INLINE_CALL op(lead.at(at), rest.at(at)...);
                });
        }

        /**
         * @brief Launches `op(first[i], rest[i]...)` over contiguous rank-1 views through zip_inplace,
         *        a plain pointer loop with its wide path and no stride multiply.
         * @param rest Views with first's extent; no two operands overlap.
         * @see modules/foundation/launch/README.md
         */
        template<typename Func, typename T, typename... Rest>
        inline void strided_zip_inplace(sycl::handler& h, const sycl::queue& q, Func op,
                                        const ContiguousView<T>& first,
                                        const ContiguousView<Rest>&... rest)
        {
            static_assert((std::is_same_v<Rest, T> && ...),
                          "Every contiguous operand of an in-place zip shares one element type.");

            const std::size_t n = static_cast<std::size_t>(first.view.extents[0]);
            zip_inplace(h, q, n, vector_aligned(first.base, rest.base...),
                        std::array<T*, 1 + sizeof...(Rest)>{first.base, rest.base...},
                        std::move(op));
        }
    } // namespace Launch
} // namespace SushiBLAS
