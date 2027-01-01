/**************************************************************************/
/* window_access.hpp                                                      */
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
 * @file window_access.hpp
 * @brief Declares WindowAccess, which reads the windows of an image as the im2col matrix.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gathered_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>

#include <SushiBLAS/spatial_kernels/window_grid.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Names the axis of a matrix that counts the windows of an image. */
        enum class WindowAxis : std::uint8_t
        {
            Rows,   /**< A row is a window, as im2col writes them. */
            Columns /**< A column is a window: the transpose of the im2col matrix. */
        };

        /**
         * @brief Reads element (r, c) of the im2col matrix of an image from the image itself, so a
         *        product over the windows needs no matrix of them.
         * @tparam Axis Which index counts the windows; the other counts a window's elements.
         * @see modules/kernels/spatial_kernels/README.md
         */
        template<WindowAxis Axis>
        struct WindowAccess
        {
            /** @brief Names the access of the transpose. */
            using Transposed =
                WindowAccess<Axis == WindowAxis::Rows ? WindowAxis::Columns : WindowAxis::Rows>;

            WindowGrid grid; /**< The windows and the image they read. */

            /** @brief Returns the offset of element (r, c), or a negative one for a padded zero. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t offset(int64_t r,
                                                                          int64_t c) const noexcept
            {
                const int64_t window = Axis == WindowAxis::Rows ? r : c;
                const int64_t element = Axis == WindowAxis::Rows ? c : r;
                return grid.offset(grid.window(static_cast<std::uint32_t>(window)),
                                   grid.tap(static_cast<std::uint32_t>(element)));
            }

            /**
             * @brief Returns element (r, c), which is zero in the padding.
             * @pre (r, c) lies inside the matrix.
             */
            template<typename T>
            [[nodiscard]] constexpr T at(const T* p, int64_t r, int64_t c) const noexcept
            {
                const int64_t element = offset(r, c);
                return element < 0 ? T(0) : p[element];
            }

            /** @brief Returns the access that reads element (r, c) as this one reads (c, r). */
            [[nodiscard]] constexpr Transposed transposed() const noexcept
            {
                return Transposed{grid};
            }

            /** @brief Returns whether every @p width channels from a multiple of it on are adjacent
             *         and start a multiple of it into the image. */
            [[nodiscard]] constexpr bool holds_whole_runs(int64_t width) const noexcept
            {
                return grid.channel_stride == 1 &&
                       static_cast<int64_t>(grid.channels.divisor()) % width == 0 &&
                       grid.pixel_stride % width == 0 && grid.row_stride % width == 0 &&
                       grid.image_stride % width == 0;
            }
        };

        /** @brief Describes the windows of an image: read in runs along a window's channels. */
        template<WindowAxis Axis>
        struct GemmOperandTraits<WindowAccess<Axis>>
            : GatheredOperandTraits<WindowAccess<Axis>, Axis == WindowAxis::Rows
                                                            ? OperandRuns::AlongRows
                                                            : OperandRuns::AlongColumns>
        {

        };
    } // namespace Kernels
} // namespace SushiBLAS
