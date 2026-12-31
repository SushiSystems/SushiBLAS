/**************************************************************************/
/* phase_pixels.hpp                                                       */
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
 * @file phase_pixels.hpp
 * @brief Declares PhasePixels, where the pixels of one stride phase lie in an image.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/spatial_kernels/stride_phase.hpp>
#include <SushiBLAS/spatial_kernels/window_grid.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Finds channel c of pixel `(n * rows + y) * cols + x` of one stride phase in the
         *        image it is part of.
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct PhasePixels
        {
            int64_t origin = 0;         /**< Offset of the first pixel in an image. */
            int64_t image_stride = 0;   /**< Elements between two images. */
            int64_t row_step = 0;       /**< Elements between two pixel rows of the phase. */
            int64_t col_step = 0;       /**< Elements between two pixels of a row. */
            int64_t channel_stride = 1; /**< Elements between two channels. */
            Launch::FastDivisor32 rows; /**< Pixel rows of the phase in an image. */
            Launch::FastDivisor32 cols; /**< Pixels of the phase in a row. */

            /** @brief Returns the offset of channel @p channel of pixel @p pixel. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t index(
                int64_t pixel, int64_t channel) const noexcept
            {
                const Launch::DivMod32 across = cols.divmod(static_cast<std::uint32_t>(pixel));
                const Launch::DivMod32 down = rows.divmod(across.quotient);
                return origin + static_cast<int64_t>(down.quotient) * image_stride +
                       static_cast<int64_t>(down.remainder) * row_step +
                       static_cast<int64_t>(across.remainder) * col_step +
                       channel * channel_stride;
            }
        };

        /**
         * @brief Returns where the pixels of one phase lie in the input of a convolution.
         * @pre The phase holds a pixel.
         */
        [[nodiscard]] constexpr PhasePixels phase_pixels(const Spatial::WindowSpan& span,
                                                         const StridePhasePair& phase)
        {
            PhasePixels pixels;
            pixels.origin =
                phase.h.phase * span.in_row_stride + phase.w.phase * span.in_col_stride;
            pixels.image_stride = span.in_batch_stride;
            pixels.row_step = span.geometry.stride_h * span.in_row_stride;
            pixels.col_step = span.geometry.stride_w * span.in_col_stride;
            pixels.channel_stride = span.in_channel_stride;
            pixels.rows = Launch::FastDivisor32(static_cast<std::uint32_t>(phase.h.pixels));
            pixels.cols = Launch::FastDivisor32(static_cast<std::uint32_t>(phase.w.pixels));
            return pixels;
        }

        /**
         * @brief Returns the grid whose window p reads, from a dense NHWC output gradient, what
         *        pixel p of a phase gathers through each of its taps.
         * @param filters Channels of the output gradient.
         * @pre The phase holds a pixel and a tap, and window_grid_holds(span).
         */
        [[nodiscard]] constexpr WindowGrid phase_output_grid(const Spatial::WindowSpan& span,
                                                             const StridePhasePair& phase,
                                                             int64_t filters)
        {
            WindowGrid grid;
            grid.image_stride = span.out_h * span.out_w * filters;
            grid.row_stride = static_cast<int32_t>(span.out_w * filters);
            grid.pixel_stride = static_cast<int32_t>(filters);
            grid.in_h = static_cast<int32_t>(span.out_h);
            grid.in_w = static_cast<int32_t>(span.out_w);
            grid.origin_h = static_cast<int32_t>(phase.h.origin);
            grid.origin_w = static_cast<int32_t>(phase.w.origin);
            grid.spread_h = static_cast<int32_t>(phase.h.spread);
            grid.spread_w = static_cast<int32_t>(phase.w.spread);
            grid.out_h = Launch::FastDivisor32(static_cast<std::uint32_t>(phase.h.pixels));
            grid.out_w = Launch::FastDivisor32(static_cast<std::uint32_t>(phase.w.pixels));
            grid.kernel_w = Launch::FastDivisor32(static_cast<std::uint32_t>(phase.w.taps));
            grid.channels = Launch::FastDivisor32(static_cast<std::uint32_t>(filters));
            return grid;
        }
    } // namespace Kernels
} // namespace SushiBLAS
