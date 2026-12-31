/**************************************************************************/
/* stride_phase.hpp                                                       */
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
 * @file stride_phase.hpp
 * @brief Declares StridePhase, the input pixels a strided convolution's gradient gathers alike.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <numeric>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds, along one axis, the pixels `phase + stride * p` and the taps that reach
         *        them: pixel p reads output `origin + p + spread * t` through tap
         *        `first_tap + tap_step * t`.
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct StridePhase
        {
            int64_t phase = 0;     /**< The first pixel. */
            int64_t pixels = 0;    /**< Pixels of the phase. */
            int64_t taps = 0;      /**< Taps that reach a pixel of the phase. */
            int64_t first_tap = 0; /**< The first of them. */
            int64_t tap_step = 1;  /**< Taps between two of them. */
            int64_t origin = 0;    /**< Output position pixel 0 reads through the first tap. */
            int64_t spread = -1;   /**< Output positions from one of the taps to the next. */
        };

        /**
         * @brief Returns the pixels of one phase of an axis and the taps that reach them.
         * @param in Pixels along the axis.
         * @param phase A pixel in `[0, stride)`.
         * @pre kernel, stride and dilation are positive.
         */
        [[nodiscard]] constexpr StridePhase stride_phase(int64_t in, int64_t kernel,
                                                         int64_t stride, int64_t dilation,
                                                         int64_t pad, int64_t phase) noexcept
        {
            StridePhase axis;
            axis.phase = phase;
            axis.pixels = in > phase ? (in - phase + stride - 1) / stride : 0;

            // Taps one period apart move the output by a whole number of positions.
            const int64_t common = std::gcd(stride, dilation);
            axis.tap_step = stride / common;
            axis.spread = -(dilation / common);

            for (int64_t tap = 0; tap < axis.tap_step && tap < kernel; ++tap)
            {
                const int64_t reach = phase + pad - tap * dilation;
                if (reach % stride != 0)
                    continue;
                axis.first_tap = tap;
                axis.origin = reach / stride;
                axis.taps = (kernel - tap + axis.tap_step - 1) / axis.tap_step;
                break;
            }
            return axis;
        }

        /** @brief Holds one phase of an image's rows and one of its columns. */
        struct StridePhasePair
        {
            StridePhase h; /**< The rows. */
            StridePhase w; /**< The columns. */

            /** @brief Returns the pixels of the phase in one image. */
            [[nodiscard]] constexpr int64_t pixels() const noexcept
            {
                return h.pixels * w.pixels;
            }

            /** @brief Returns the taps that reach each of its pixels. */
            [[nodiscard]] constexpr int64_t taps() const noexcept
            {
                return h.taps * w.taps;
            }
        };

        /** @brief Returns how many phases the input pixels of a convolution fall into. */
        [[nodiscard]] constexpr int64_t stride_phase_count(
            const Spatial::ConvGeometry& g) noexcept
        {
            return g.stride_h * g.stride_w;
        }

        /**
         * @brief Returns phase @p index of the input pixels of a convolution over @p span.
         * @pre index lies in `[0, stride_phase_count(span.geometry))`.
         */
        [[nodiscard]] constexpr StridePhasePair stride_phase_of(const Spatial::WindowSpan& span,
                                                                int64_t index) noexcept
        {
            const Spatial::ConvGeometry& g = span.geometry;
            return StridePhasePair{
                stride_phase(span.in_h, g.kernel_h, g.stride_h, g.dilation_h, g.pad_top,
                             index / g.stride_w),
                stride_phase(span.in_w, g.kernel_w, g.stride_w, g.dilation_w, g.pad_left,
                             index % g.stride_w)};
        }
    } // namespace Kernels
} // namespace SushiBLAS
