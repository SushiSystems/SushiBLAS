/**************************************************************************/
/* unit_diagonal.hpp                                                      */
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
 * @file unit_diagonal.hpp
 * @brief Declares UnitDiagonal, the brick decorator whose diagonal reads as one and is never loaded.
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
         * @brief Reads op(X) through another brick, except that element (i, i) reads as T(1)
         *        without a load; the windows and the cursor walk are the wrapped brick's.
         * @tparam Brick A matrix brick, as MatrixBrickCheck states.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Brick>
        struct UnitDiagonal
        {
            /** @brief Names the cursor of the wrapped brick. */
            using Cursor = typename Brick::Cursor;

            static constexpr bool K_HAS_CURSOR = Brick::K_HAS_CURSOR; /**< As the wrapped brick. */
            static constexpr bool K_STRIDED = false;  /**< A staged row would hold the stored diagonal. */
            static constexpr bool K_WRITABLE = false; /**< The diagonal read is not stored. */

            Brick inner; /**< The brick that reads every element off the diagonal. */

            /** @brief Returns T(1) on the diagonal and element (r, c) of op(X) elsewhere. */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t r,
                                                                 int64_t c) const noexcept
            {
                return (c == r) ? T(1) : inner.at(p, r, c);
            }

            /** @brief Returns the wrapped brick's window of a row. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr RowSpan<Cursor> window(
                int64_t row, int64_t cols) const noexcept
            {
                return inner.window(row, cols);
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

            /** @brief Returns T(1) on the diagonal, else element (r, c) read where the cursor stands. */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t r, int64_t c,
                                                                 const Cursor& walk) const noexcept
            {
                return (c == r) ? T(1) : inner.at(p, r, c, walk);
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

            /** @brief Returns the brick of the transpose of op(X), its diagonal read as T(1). */
            [[nodiscard]] constexpr UnitDiagonal transposed() const noexcept
            {
                return UnitDiagonal{inner.transposed()};
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
