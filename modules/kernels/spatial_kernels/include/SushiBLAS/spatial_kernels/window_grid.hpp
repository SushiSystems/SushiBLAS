/**************************************************************************/
/* window_grid.hpp                                                        */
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
 * @file window_grid.hpp
 * @brief Declares WindowGrid, which finds the element a tap of a sliding window reads.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <limits>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the windows of an NHWC image and finds what each of their taps reads,
         *        without a hardware division.
         *
         * Window `(n * out_h + y) * out_w + x` stands at output position (n, y, x), and element
         * `(r * kernel_w + s) * channels + c` of it is channel c under tap (r, s).
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct WindowGrid
        {
            /** @brief The offset of an element under a tap that lies in the padding. */
            static constexpr int64_t K_PADDING = -1;

            /** @brief Holds where one window starts. */
            struct Window
            {
                int64_t image = 0; /**< Offset of the window's image. */
                int32_t h = 0;     /**< Input row of tap row 0; may lie in the padding. */
                int32_t w = 0;     /**< Input column of tap column 0; may lie in the padding. */
            };

            /** @brief Holds what one element of a window adds to the window's start. */
            struct Tap
            {
                int64_t channel = 0; /**< Offset of the channel inside its pixel. */
                int32_t h = 0;       /**< Input rows from tap row 0. */
                int32_t w = 0;       /**< Input columns from tap column 0. */
            };

            int64_t image_stride = 0;       /**< Elements between two images. */
            int64_t channel_stride = 1;     /**< Elements between two channels of a pixel. */
            int32_t row_stride = 0;         /**< Elements between two rows of an image. */
            int32_t pixel_stride = 0;       /**< Elements between two pixels of a row. */
            int32_t in_h = 0;               /**< Rows of an image. */
            int32_t in_w = 0;               /**< Pixels of a row. */
            int32_t origin_h = 0;           /**< Input row of tap row 0 of the first window. */
            int32_t origin_w = 0;           /**< Input column of tap column 0 of that window. */
            int32_t step_h = 1;             /**< Input rows between two windows. */
            int32_t step_w = 1;             /**< Input columns between two windows. */
            int32_t spread_h = 1;           /**< Input rows between tap rows; may be negative. */
            int32_t spread_w = 1;           /**< Input columns between two taps; may be negative. */
            Launch::FastDivisor32 out_h;    /**< Rows of windows in an image. */
            Launch::FastDivisor32 out_w;    /**< Windows in a row. */
            Launch::FastDivisor32 kernel_w; /**< Taps in a tap row. */
            Launch::FastDivisor32 channels; /**< Channels under one tap. */

            /** @brief Returns where window @p index starts. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr Window window(
                std::uint32_t index) const noexcept
            {
                const Launch::DivMod32 across = out_w.divmod(index);
                const Launch::DivMod32 down = out_h.divmod(across.quotient);
                return Window{static_cast<int64_t>(down.quotient) * image_stride,
                              origin_h + static_cast<int32_t>(down.remainder) * step_h,
                              origin_w + static_cast<int32_t>(across.remainder) * step_w};
            }

            /** @brief Returns what element @p index of a window adds to the window's start. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr Tap tap(
                std::uint32_t index) const noexcept
            {
                const Launch::DivMod32 deep = channels.divmod(index);
                const Launch::DivMod32 across = kernel_w.divmod(deep.quotient);
                return Tap{static_cast<int64_t>(deep.remainder) * channel_stride,
                           static_cast<int32_t>(across.quotient) * spread_h,
                           static_cast<int32_t>(across.remainder) * spread_w};
            }

            /** @brief Returns the offset of what @p tap reads for @p window, or K_PADDING. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t offset(
                const Window& window, const Tap& tap) const noexcept
            {
                const int32_t h = window.h + tap.h;
                const int32_t w = window.w + tap.w;
                // A negative coordinate wraps past every extent, so one comparison sees both ends.
                const bool inside =
                    static_cast<std::uint32_t>(h) < static_cast<std::uint32_t>(in_h) &&
                    static_cast<std::uint32_t>(w) < static_cast<std::uint32_t>(in_w);
                if (!inside)
                    return K_PADDING;
                return window.image + static_cast<int64_t>(h) * row_stride +
                       static_cast<int64_t>(w) * pixel_stride + tap.channel;
            }
        };

        /**
         * @brief Returns whether 32 bits hold the windows of a span, the elements of a window, and
         *        the coordinates and strides inside one image, as WindowGrid stores them.
         */
        [[nodiscard]] constexpr bool window_grid_holds(const Spatial::WindowSpan& span) noexcept
        {
            constexpr int64_t K_MOST = std::numeric_limits<int32_t>::max();
            const Spatial::ConvGeometry& g = span.geometry;
            const int64_t reach_h =
                span.out_h * g.stride_h + g.kernel_h * g.dilation_h + g.pad_top;
            const int64_t reach_w =
                span.out_w * g.stride_w + g.kernel_w * g.dilation_w + g.pad_left;
            return span.windows() <= K_MOST && span.patch_elements() <= K_MOST &&
                   span.in_h + reach_h <= K_MOST && span.in_w + reach_w <= K_MOST &&
                   span.in_row_stride <= K_MOST && span.in_col_stride <= K_MOST;
        }

        /**
         * @brief Returns the grid of the windows a convolution over @p span reads.
         * @pre window_grid_holds(span), and every extent of span is positive.
         */
        [[nodiscard]] constexpr WindowGrid window_grid(const Spatial::WindowSpan& span)
        {
            const Spatial::ConvGeometry& g = span.geometry;
            WindowGrid grid;
            grid.image_stride = span.in_batch_stride;
            grid.channel_stride = span.in_channel_stride;
            grid.row_stride = static_cast<int32_t>(span.in_row_stride);
            grid.pixel_stride = static_cast<int32_t>(span.in_col_stride);
            grid.in_h = static_cast<int32_t>(span.in_h);
            grid.in_w = static_cast<int32_t>(span.in_w);
            grid.origin_h = static_cast<int32_t>(-g.pad_top);
            grid.origin_w = static_cast<int32_t>(-g.pad_left);
            grid.step_h = static_cast<int32_t>(g.stride_h);
            grid.step_w = static_cast<int32_t>(g.stride_w);
            grid.spread_h = static_cast<int32_t>(g.dilation_h);
            grid.spread_w = static_cast<int32_t>(g.dilation_w);
            grid.out_h = Launch::FastDivisor32(static_cast<std::uint32_t>(span.out_h));
            grid.out_w = Launch::FastDivisor32(static_cast<std::uint32_t>(span.out_w));
            grid.kernel_w = Launch::FastDivisor32(static_cast<std::uint32_t>(g.kernel_w));
            grid.channels = Launch::FastDivisor32(static_cast<std::uint32_t>(span.channels));
            return grid;
        }
    } // namespace Kernels
} // namespace SushiBLAS
