/**************************************************************************/
/* packed_cells.hpp                                                       */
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
 * @file packed_cells.hpp
 * @brief Declares PackedCells, the cells of a rank update on the stored triangle of a packed matrix.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/rank_update_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Visits the stored triangle of a packed matrix over a launch that covers the
         *        whole square, the fastest work-item index along a stored line.
         * @see modules/kernels/blas_kernels/README.md
         */
        struct PackedCells
        {
            PackedAccess access; /**< How the packed triangle is addressed; never transposed. */

            /** @brief Returns the extent of the slower work-item index. */
            [[nodiscard]] constexpr std::size_t extent0() const noexcept
            {
                return static_cast<std::size_t>(access.order);
            }

            /** @brief Returns the extent of the faster work-item index. */
            [[nodiscard]] constexpr std::size_t extent1() const noexcept
            {
                return static_cast<std::size_t>(access.order);
            }

            /** @brief Returns whether the slower work-item index runs over the rows. */
            [[nodiscard]] constexpr bool rows_are_slow() const noexcept
            {
                return access.by_rows;
            }

            /** @brief Returns the element a work-item pair visits. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr Indexing::GridCoord coord(
                int64_t first, int64_t second) const noexcept
            {
                return Indexing::element_coord(first, second, !access.by_rows);
            }

            /** @brief Returns whether element (i, j) lies in the stored triangle. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr bool holds(int64_t i,
                                                                       int64_t j) const noexcept
            {
                return access.holds(i, j);
            }

            /**
             * @brief Returns the offset of element (i, j) in the packed storage.
             * @pre holds(i, j).
             */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t index(int64_t i,
                                                                          int64_t j) const noexcept
            {
                return access.index(i, j);
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
