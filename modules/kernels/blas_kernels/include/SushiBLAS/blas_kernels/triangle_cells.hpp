/**************************************************************************/
/* triangle_cells.hpp                                                     */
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
 * @file triangle_cells.hpp
 * @brief Declares TriangleCells, the cells of a rank update that visits one triangle of a dense square matrix.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/rank_update_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Visits the elements of one triangle of a dense n x n matrix, diagonal included,
         *        over a launch that covers the whole square.
         * @see modules/kernels/blas_kernels/README.md
         */
        struct TriangleCells
        {
            bool row_major = false; /**< Whether a row of the matrix is contiguous. */
            bool upper = false;     /**< Whether the upper triangle is the one updated. */
            int64_t order = 0;      /**< Rows, and columns, of the matrix. */
            int64_t ld = 0;         /**< Elements between the starts of two stored lines. */

            /** @brief Returns the extent of the slower work-item index. */
            [[nodiscard]] constexpr std::size_t extent0() const noexcept
            {
                return static_cast<std::size_t>(order);
            }

            /** @brief Returns the extent of the faster work-item index. */
            [[nodiscard]] constexpr std::size_t extent1() const noexcept
            {
                return static_cast<std::size_t>(order);
            }

            /** @brief Returns whether the slower work-item index runs over the rows. */
            [[nodiscard]] constexpr bool rows_are_slow() const noexcept
            {
                return row_major;
            }

            /** @brief Returns the element a work-item pair visits. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr Indexing::GridCoord coord(
                int64_t first, int64_t second) const noexcept
            {
                return Indexing::element_coord(first, second, !row_major);
            }

            /** @brief Returns whether element (i, j) lies in the triangle updated. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr bool holds(int64_t i,
                                                                       int64_t j) const noexcept
            {
                return !Indexing::outside_triangle(upper, i, j);
            }

            /** @brief Returns the offset of element (i, j). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t index(int64_t i,
                                                                          int64_t j) const noexcept
            {
                return Indexing::layout_offset(row_major, i, j, ld);
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
