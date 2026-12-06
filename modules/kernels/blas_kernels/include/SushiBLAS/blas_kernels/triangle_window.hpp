/**************************************************************************/
/* triangle_window.hpp                                                    */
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
 * @file triangle_window.hpp
 * @brief Declares TriangleWindow, the brick decorator that clips each row window to one triangle.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/row_span.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Reads op(X) through another brick and clips row i's window to [i, end) for the
         *        upper triangle or [first, i] for the lower one, the diagonal kept.
         * @tparam Brick A matrix brick, as MatrixBrickCheck states.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Brick>
        struct TriangleWindow
        {
            /** @brief Names the cursor of the wrapped brick. */
            using Cursor = typename Brick::Cursor;

            static constexpr bool K_HAS_CURSOR = Brick::K_HAS_CURSOR; /**< As the wrapped brick. */
            static constexpr bool K_STRIDED = Brick::K_STRIDED;       /**< As the wrapped brick. */
            static constexpr bool K_WRITABLE = Brick::K_WRITABLE;     /**< As the wrapped brick. */

            Brick inner;        /**< The brick that reads op(X). */
            bool upper = false; /**< Whether the window keeps the columns from the diagonal on. */

            /** @brief Returns element (r, c) of op(X), read by the wrapped brick. */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t r,
                                                                 int64_t c) const noexcept
            {
                return inner.at(p, r, c);
            }

            /** @brief Returns the offset of element (r, c), as the wrapped brick gives it. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t index(int64_t r,
                                                                          int64_t c) const noexcept
            {
                return inner.index(r, c);
            }

            /** @brief Returns the wrapped brick's window of a row, clipped to the triangle. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr RowSpan<Cursor> window(
                int64_t row, int64_t cols) const noexcept
            {
                const RowSpan<Cursor> whole = inner.window(row, cols);
                int64_t first = whole.first;
                int64_t last = whole.last();
                if (upper)
                    first = first > row ? first : row;
                else
                    last = last < row + 1 ? last : row + 1;
                return RowSpan<Cursor>{first, last > first ? last - first : int64_t{0},
                                       inner.cursor(row, first)};
            }

            /** @brief Returns the wrapped brick's cursor on element (r, c). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr Cursor cursor(int64_t r,
                                                                          int64_t c) const noexcept
            {
                return inner.cursor(r, c);
            }

            /** @brief Moves a cursor of row r from column c to column c + 1. */
            SUSHIBLAS_ALWAYS_INLINE constexpr void advance(Cursor& walk, int64_t r,
                                                           int64_t c) const noexcept
            {
                inner.advance(walk, r, c);
            }

            /** @brief Moves a cursor of row r from column c to column c - 1. */
            SUSHIBLAS_ALWAYS_INLINE constexpr void retreat(Cursor& walk, int64_t r,
                                                           int64_t c) const noexcept
            {
                inner.retreat(walk, r, c);
            }

            /** @brief Returns element (r, c), read by the wrapped brick where the cursor stands. */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t r, int64_t c,
                                                                 const Cursor& walk) const noexcept
            {
                return inner.at(p, r, c, walk);
            }

            /** @brief Returns whether consecutive columns of a row are adjacent in storage. */
            [[nodiscard]] constexpr bool contiguous_rows() const noexcept
            {
                return inner.contiguous_rows();
            }

            /** @brief Returns whether consecutive rows of a column are adjacent in storage. */
            [[nodiscard]] constexpr bool contiguous_columns() const noexcept
            {
                return inner.contiguous_columns();
            }

            /** @brief Returns whether a complex element is conjugated on read. */
            [[nodiscard]] constexpr bool conjugated() const noexcept
            {
                return inner.conjugated();
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
