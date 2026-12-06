/**************************************************************************/
/* matrix_brick.hpp                                                       */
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
 * @file matrix_brick.hpp
 * @brief Declares MatrixBrickCheck, the compile-time check that a type keeps the matrix brick contract.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include <SushiBLAS/blas_kernels/row_span.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Detail
        {
            /** @brief Is true when B declares K_HAS_CURSOR, K_STRIDED and K_WRITABLE as bools. */
            template<typename B, typename = void>
            struct HasBrickCapabilities : std::false_type
            {

            };

            /** @brief Is true when B declares K_HAS_CURSOR, K_STRIDED and K_WRITABLE as bools. */
            template<typename B>
            struct HasBrickCapabilities<B, std::void_t<decltype(B::K_HAS_CURSOR),
                                                       decltype(B::K_STRIDED),
                                                       decltype(B::K_WRITABLE)>>
                : std::bool_constant<
                      std::is_same<std::decay_t<decltype(B::K_HAS_CURSOR)>, bool>::value &&
                      std::is_same<std::decay_t<decltype(B::K_STRIDED)>, bool>::value &&
                      std::is_same<std::decay_t<decltype(B::K_WRITABLE)>, bool>::value>
            {

            };

            /** @brief Is true when `b.at(p, row, col)` returns a T. */
            template<typename B, typename T, typename = void>
            struct HasElementRead : std::false_type
            {

            };

            /** @brief Is true when `b.at(p, row, col)` returns a T. */
            template<typename B, typename T>
            struct HasElementRead<B, T, std::void_t<decltype(std::declval<const B&>().at(
                                            std::declval<const T*>(), int64_t{}, int64_t{}))>>
                : std::is_same<decltype(std::declval<const B&>().at(std::declval<const T*>(),
                                                                    int64_t{}, int64_t{})),
                               T>
            {

            };

            /** @brief Is true when `b.window(row, cols)` returns a RowSpan of B's cursor. */
            template<typename B, typename = void>
            struct HasRowWindow : std::false_type
            {

            };

            /** @brief Is true when `b.window(row, cols)` returns a RowSpan of B's cursor. */
            template<typename B>
            struct HasRowWindow<B, std::void_t<typename B::Cursor,
                                               decltype(std::declval<const B&>().window(
                                                   int64_t{}, int64_t{}))>>
                : std::is_same<decltype(std::declval<const B&>().window(int64_t{}, int64_t{})),
                               RowSpan<typename B::Cursor>>
            {

            };

            /** @brief Is true when B has cursor(r, c), advance, retreat and at(p, r, c, cursor). */
            template<typename B, typename T, typename = void>
            struct HasCursorWalk : std::false_type
            {

            };

            /** @brief Is true when B has cursor(r, c), advance, retreat and at(p, r, c, cursor). */
            template<typename B, typename T>
            struct HasCursorWalk<B, T, std::void_t<
                decltype(std::declval<const B&>().advance(
                    std::declval<typename B::Cursor&>(), int64_t{}, int64_t{})),
                decltype(std::declval<const B&>().retreat(
                    std::declval<typename B::Cursor&>(), int64_t{}, int64_t{})),
                decltype(std::declval<const B&>().at(std::declval<const T*>(), int64_t{},
                                                     int64_t{},
                                                     std::declval<const typename B::Cursor&>()))>>
                : std::bool_constant<
                      std::is_same<decltype(std::declval<const B&>().cursor(int64_t{}, int64_t{})),
                                   typename B::Cursor>::value &&
                      std::is_same<decltype(std::declval<const B&>().at(
                                       std::declval<const T*>(), int64_t{}, int64_t{},
                                       std::declval<const typename B::Cursor&>())),
                                   T>::value>
            {

            };

            /** @brief Is true when `b.index(row, col)` returns an int64_t offset. */
            template<typename B, typename = void>
            struct HasElementIndex : std::false_type
            {

            };

            /** @brief Is true when `b.index(row, col)` returns an int64_t offset. */
            template<typename B>
            struct HasElementIndex<B, std::void_t<decltype(std::declval<const B&>().index(
                                          int64_t{}, int64_t{}))>>
                : std::is_same<decltype(std::declval<const B&>().index(int64_t{}, int64_t{})),
                               int64_t>
            {

            };

            /** @brief Is true when B answers contiguous_rows, contiguous_columns and conjugated. */
            template<typename B, typename = void>
            struct HasStorageQueries : std::false_type
            {

            };

            /** @brief Is true when B answers contiguous_rows, contiguous_columns and conjugated. */
            template<typename B>
            struct HasStorageQueries<B, std::void_t<
                decltype(std::declval<const B&>().contiguous_rows()),
                decltype(std::declval<const B&>().contiguous_columns()),
                decltype(std::declval<const B&>().conjugated())>>
                : std::bool_constant<
                      std::is_same<decltype(std::declval<const B&>().contiguous_rows()),
                                   bool>::value &&
                      std::is_same<decltype(std::declval<const B&>().contiguous_columns()),
                                   bool>::value &&
                      std::is_same<decltype(std::declval<const B&>().conjugated()), bool>::value>
            {

            };
        } // namespace Detail

        /**
         * @brief Fails to compile, one message per broken clause, unless B is a matrix brick
         *        of element type T: addressing, row window, capabilities and storage queries.
         * @tparam B The brick type checked.
         * @tparam T The element type B is read with.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename B, typename T>
        struct MatrixBrickCheck
        {
            static_assert(Detail::HasBrickCapabilities<B>::value,
                          "A matrix brick declares bool K_HAS_CURSOR, K_STRIDED and K_WRITABLE.");
            static_assert(Detail::HasElementRead<B, T>::value,
                          "A matrix brick reads element (row, col) as at(p, row, col) -> T.");
            static_assert(Detail::HasRowWindow<B>::value,
                          "A matrix brick names its Cursor and returns window(row, cols) as a "
                          "RowSpan<Cursor>.");
            static_assert(!B::K_HAS_CURSOR || Detail::HasCursorWalk<B, T>::value,
                          "A brick with K_HAS_CURSOR has cursor, advance, retreat and "
                          "at(p, row, col, cursor) -> T.");
            static_assert(!B::K_WRITABLE || Detail::HasElementIndex<B>::value,
                          "A brick with K_WRITABLE gives index(row, col) -> int64_t.");
            static_assert(Detail::HasStorageQueries<B>::value,
                          "A matrix brick answers contiguous_rows(), contiguous_columns() and "
                          "conjugated() as bools.");

            static constexpr bool value = true; /**< Reached only when every clause holds. */
        };
    } // namespace Kernels
} // namespace SushiBLAS
