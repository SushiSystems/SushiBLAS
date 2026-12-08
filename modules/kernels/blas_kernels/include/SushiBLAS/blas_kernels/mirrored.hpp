/**************************************************************************/
/* mirrored.hpp                                                           */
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
 * @file mirrored.hpp
 * @brief Declares Mirrored, the brick decorator that reads a symmetric or Hermitian matrix from one stored triangle.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/mirrored_cursor.hpp>
#include <SushiBLAS/blas_kernels/row_span.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Reads element (r, c) of the full matrix from the stored triangle, through the
         *        transpose and Conj::apply off it, and the diagonal through Conj::diagonal.
         * @tparam Brick A matrix brick with a cursor and transposed(); its window may be whole.
         * @tparam Conj Unconjugated for a symmetric matrix, Conjugated for a Hermitian one.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Brick, typename Conj>
        struct Mirrored
        {
            static_assert(Brick::K_HAS_CURSOR, "Mirrored walks a row with the stored brick's cursor.");

            /** @brief Names the pair of cursors, one each side of the diagonal. */
            using Cursor = MirroredCursor<typename Brick::Cursor>;

            static constexpr bool K_HAS_CURSOR = true; /**< A row is walked by two cursors. */
            static constexpr bool K_STRIDED = false;   /**< A row spans two strides. */
            static constexpr bool K_WRITABLE = false;  /**< Half the elements read are not stored. */

            Brick stored;       /**< Reads the stored triangle. */
            Brick mirror;       /**< Reads the transpose of the stored triangle. */
            bool upper = false; /**< Whether the stored triangle is the upper one. */

            /** @brief Returns element (r, c) of the full matrix from one read of the triangle. */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t r,
                                                                 int64_t c) const noexcept
            {
                if (r == c)
                    return Conj::diagonal(stored.at(p, r, r));
                const bool on_stored_side = upper ? (r < c) : (r > c);
                return on_stored_side ? stored.at(p, r, c) : Conj::apply(stored.at(p, c, r));
            }

            /** @brief Returns the columns of row `row` that are not zero by structure. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr RowSpan<Cursor> window(
                int64_t row, int64_t cols) const noexcept
            {
                const int64_t first = below().window(row, cols).first;
                const int64_t last = above().window(row, cols).last();
                return RowSpan<Cursor>{first, last > first ? last - first : int64_t{0},
                                       cursor(row, first)};
            }

            /** @brief Returns the cursors of row r with the one on column c's side standing on c. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr Cursor cursor(int64_t r,
                                                                          int64_t c) const noexcept
            {
                return Cursor{below().cursor(r, c < r ? c : r - 1),
                              above().cursor(r, c > r ? c : r + 1)};
            }

            /** @brief Moves the cursors of row r from column c to column c + 1. */
            SUSHIBLAS_ALWAYS_INLINE constexpr void advance(Cursor& walk, int64_t r,
                                                           int64_t c) const noexcept
            {
                // The below cursor stays on r - 1, where a retreat across the diagonal expects it.
                if (c < r - 1)
                    below().advance(walk.below, r, c);
                else if (c > r)
                    above().advance(walk.above, r, c);
            }

            /** @brief Moves the cursors of row r from column c to column c - 1. */
            SUSHIBLAS_ALWAYS_INLINE constexpr void retreat(Cursor& walk, int64_t r,
                                                           int64_t c) const noexcept
            {
                // The above cursor stays on r + 1, where an advance across the diagonal expects it.
                if (c > r + 1)
                    above().retreat(walk.above, r, c);
                else if (c < r)
                    below().retreat(walk.below, r, c);
            }

            /** @brief Returns element (r, c) of the full matrix, read where the cursors stand. */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T at(const T* p, int64_t r, int64_t c,
                                                                 const Cursor& walk) const noexcept
            {
                if (c == r)
                    return Conj::diagonal(stored.at(p, r, r));
                if (c < r)
                {
                    const T value = below().at(p, r, c, walk.below);
                    return upper ? Conj::apply(value) : value;
                }
                const T value = above().at(p, r, c, walk.above);
                return upper ? value : Conj::apply(value);
            }

            /** @brief Returns false: a row is read from two lines of storage. */
            [[nodiscard]] constexpr bool contiguous_rows() const noexcept
            {
                return false;
            }

            /** @brief Returns false: a column is read from two lines of storage. */
            [[nodiscard]] constexpr bool contiguous_columns() const noexcept
            {
                return false;
            }

            /** @brief Returns whether the stored brick conjugates a complex element on read. */
            [[nodiscard]] constexpr bool conjugated() const noexcept
            {
                return stored.conjugated();
            }

            /** @brief Returns whether the stored triangle is the upper one. */
            [[nodiscard]] constexpr bool stores_upper() const noexcept
            {
                return upper;
            }

            /** @brief Returns whether consecutive columns of a stored row are adjacent. */
            [[nodiscard]] constexpr bool stored_by_rows() const noexcept
            {
                return stored.contiguous_rows();
            }

            /** @brief Returns the columns the stored brick holds in row r. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr auto stored_row(
                int64_t r, int64_t cols) const noexcept
            {
                return stored.window(r, cols);
            }

            /** @brief Returns the rows the stored brick holds in column c. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr auto stored_column(
                int64_t c, int64_t rows) const noexcept
            {
                return mirror.window(c, rows);
            }

            /**
             * @brief Returns stored element (r, c) as the stored brick reads it.
             * @pre (r, c) lies on the stored side, inside the stored row r.
             */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr T read_stored(const T* p, int64_t r,
                                                                          int64_t c) const noexcept
            {
                return stored.at(p, r, c);
            }

            /** @brief Returns element (c, r) of the full matrix from stored element (r, c). */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr T mirror_element(T v) noexcept
            {
                return Conj::apply(v);
            }

            /** @brief Returns a diagonal element of the full matrix from the stored one. */
            template<typename T>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr T diagonal_element(T v) noexcept
            {
                return Conj::diagonal(v);
            }

        private:
            /** @brief Returns the brick that reads the columns left of the diagonal. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr const Brick& below() const noexcept
            {
                return upper ? mirror : stored;
            }

            /** @brief Returns the brick that reads the columns right of the diagonal. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr const Brick& above() const noexcept
            {
                return upper ? stored : mirror;
            }
        };

        namespace Detail
        {
            /** @brief Is true when `b.stores_upper()` names the triangle the brick stores. */
            template<typename B, typename = void>
            struct KnowsStoredTriangle : std::false_type
            {
            };

            /** @brief Is true when `b.stores_upper()` names the triangle the brick stores. */
            template<typename B>
            struct KnowsStoredTriangle<B, std::void_t<decltype(std::declval<const B&>()
                                                                   .stores_upper())>>
                : std::true_type
            {
            };
        } // namespace Detail

        /**
         * @brief Builds the Mirrored brick of a triangle whose brick names the side it stores.
         * @tparam Conj Unconjugated for a symmetric matrix, Conjugated for a Hermitian one.
         * @tparam Brick A brick with stores_upper(): a band or packed triangle.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Conj, typename Brick>
        [[nodiscard]] constexpr Mirrored<Brick, Conj> mirrored(const Brick& stored) noexcept
        {
            static_assert(Detail::KnowsStoredTriangle<Brick>::value,
                          "A brick without stores_upper() is mirrored with an explicit upper flag.");
            return Mirrored<Brick, Conj>{stored, stored.transposed(), stored.stores_upper()};
        }

        /**
         * @brief Builds the Mirrored brick of a dense matrix of which one triangle is read.
         * @tparam Conj Unconjugated for a symmetric matrix, Conjugated for a Hermitian one.
         * @param upper Whether the triangle read is the upper one.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Conj, typename Brick>
        [[nodiscard]] constexpr Mirrored<Brick, Conj> mirrored(const Brick& stored,
                                                               bool upper) noexcept
        {
            static_assert(!Detail::KnowsStoredTriangle<Brick>::value,
                          "A brick with stores_upper() names its own triangle; drop the flag.");
            return Mirrored<Brick, Conj>{stored, stored.transposed(), upper};
        }
    } // namespace Kernels
} // namespace SushiBLAS
