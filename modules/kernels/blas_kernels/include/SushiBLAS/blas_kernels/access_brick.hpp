/**************************************************************************/
/* access_brick.hpp                                                       */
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
 * @file access_brick.hpp
 * @brief Declares AccessBrick, the matrix brick that reads op(X) through one stored addressing.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <utility>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/blas_seam_kernels/row_cursor.hpp>

#include <SushiBLAS/blas_kernels/access_capabilities.hpp>
#include <SushiBLAS/blas_kernels/row_span.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Reads op(X) through an addressing and gives each row the columns it stores.
         * @tparam Access OperandAccess, BandAccess or PackedAccess, with AccessCapabilities
         *         specialised for it.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Access>
        struct AccessBrick
        {
            /** @brief Names the cursor that walks a row: the addressing's RowCursor. */
            using Cursor = RowCursor;

            static constexpr bool K_HAS_CURSOR = true; /**< A row is walked by RowCursor. */
            static constexpr bool K_STRIDED =
                AccessCapabilities<Access>::K_STRIDED; /**< Whether a row has one stride. */
            static constexpr bool K_WRITABLE = true;   /**< Every element read can be written. */

            Access access; /**< How element (row, col) of op(X) is addressed. */

            /**
             * @brief Returns element (r, c) of op(X).
             * @pre (r, c) lies inside op(X) and inside what the addressing stores.
             */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t r,
                                                                 int64_t c) const noexcept
            {
                return access.at(p, r, c);
            }

            /** @brief Returns the offset of element (r, c) of op(X) from the first one stored. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t index(int64_t r,
                                                                          int64_t c) const noexcept
            {
                return access.index(r, c);
            }

            /**
             * @brief Returns the stored columns of row `row` of an op(X) of `cols` columns.
             * @return An empty window, count zero, when the row stores nothing.
             */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr RowSpan<Cursor> window(
                int64_t row, int64_t cols) const noexcept
            {
                const int64_t first = access.first_column(row);
                const int64_t last = access.end_column(row, cols);
                return RowSpan<Cursor>{first, last > first ? last - first : int64_t{0},
                                       access.row_cursor(row, first)};
            }

            /** @brief Returns a cursor on element (r, c) of op(X) that walks row r. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr Cursor cursor(int64_t r,
                                                                          int64_t c) const noexcept
            {
                return access.row_cursor(r, c);
            }

            /** @brief Moves a cursor of row r from column c to column c + 1. */
            SUSHIBLAS_ALWAYS_INLINE constexpr void advance(Cursor& walk, int64_t,
                                                           int64_t) const noexcept
            {
                walk.advance();
            }

            /** @brief Moves a cursor of row r from column c to column c - 1. */
            SUSHIBLAS_ALWAYS_INLINE constexpr void retreat(Cursor& walk, int64_t,
                                                           int64_t) const noexcept
            {
                walk.retreat();
            }

            /**
             * @brief Returns element (r, c) of op(X), read where a cursor on it stands.
             * @pre The cursor stands on (r, c), inside what the addressing stores.
             */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t, int64_t,
                                                                 const Cursor& walk) const noexcept
            {
                return access.at(p, walk);
            }

            /** @brief Returns whether consecutive columns of a row are adjacent in storage. */
            [[nodiscard]] constexpr bool contiguous_rows() const noexcept
            {
                return AccessCapabilities<Access>::contiguous_rows(access);
            }

            /** @brief Returns whether consecutive rows of a column are adjacent in storage. */
            [[nodiscard]] constexpr bool contiguous_columns() const noexcept
            {
                return AccessCapabilities<Access>::contiguous_columns(access);
            }

            /** @brief Returns whether a complex element is conjugated on read. */
            [[nodiscard]] constexpr bool conjugated() const noexcept
            {
                return access.conjugated;
            }

            /**
             * @brief Returns whether the stored triangle is the upper one; exists only for an
             *        addressing whose AccessCapabilities names stores_upper.
             */
            template<typename A = Access>
            [[nodiscard]] constexpr auto stores_upper() const noexcept
                -> decltype(AccessCapabilities<A>::stores_upper(std::declval<const A&>()))
            {
                return AccessCapabilities<A>::stores_upper(access);
            }

            /** @brief Returns the brick of the transpose of op(X), with the same conjugation. */
            [[nodiscard]] constexpr AccessBrick transposed() const noexcept
            {
                return AccessBrick{access.transposed()};
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
