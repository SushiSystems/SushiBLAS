/**************************************************************************/
/* convolution.hpp                                                        */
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
 * @file convolution.hpp
 * @brief Defines the reference kernels of a convolution and of its two gradients.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/narrow.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/reference/reference_accumulator.hpp>

#include <SushiBLAS/spatial_kernels/convolution_finish.hpp>
#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            /**
             * @brief Computes each output of a convolution over an NHWC image.
             * @param span The input's layout and the window; its `out_*_stride` are not read.
             * @param weights A dense `[filters, kernel_h, kernel_w, channels]` bank.
             * @param out Dense `[batch, out_h, out_w, filters]`; every element is written.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            void convolution(const Spatial::WindowSpan& span, int64_t filters, const T* in,
                             const T* weights, const ConvolutionFinish& finish, T* out)
            {
                using RW = ReferenceAccumulator<T>;
                const Spatial::ConvGeometry& g = span.geometry;
                const int64_t patch = span.patch_elements();

                for (int64_t flat = 0; flat < span.windows() * filters; ++flat)
                {
                    const int64_t window = flat / filters;
                    const int64_t f = flat % filters;
                    const Indexing::WindowCoord at =
                        Indexing::window_coord(window, span.out_h, span.out_w);
                    ReferenceSum<T> sum;
                    for (int64_t element = 0; element < patch; ++element)
                    {
                        const Indexing::TapCoord tap =
                            Indexing::tap_coord(element, span.channels, g.kernel_w);
                        const int64_t h_in = Indexing::gather_coord(at.h_o, g.stride_h, g.pad_top,
                                                                    tap.r, g.dilation_h);
                        const int64_t w_in = Indexing::gather_coord(at.w_o, g.stride_w, g.pad_left,
                                                                    tap.s, g.dilation_w);
                        if (!Indexing::in_extent(h_in, span.in_h) ||
                            !Indexing::in_extent(w_in, span.in_w))
                            continue;
                        sum.add(RW(in[Indexing::input_strides(span).offset(at.n, h_in, w_in,
                                                                           tap.c)]) *
                                RW(weights[f * patch + element]));
                    }
                    out[flat] = finish(Kernels::narrow<T>(sum.value()), window, f);
                }
            }

            /**
             * @brief Computes the gradient of a convolution's filters from that of its output.
             * @param dy Dense `[batch, out_h, out_w, filters]`.
             * @param dweights Dense `[filters, kernel_h, kernel_w, channels]`; all is written.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            void convolution_weights_backward(const Spatial::WindowSpan& span, int64_t filters,
                                              const T* dy, const T* in, T* dweights)
            {
                using RW = ReferenceAccumulator<T>;
                const Spatial::ConvGeometry& g = span.geometry;
                const int64_t patch = span.patch_elements();

                for (int64_t flat = 0; flat < filters * patch; ++flat)
                {
                    const int64_t f = flat / patch;
                    const Indexing::TapCoord tap =
                        Indexing::tap_coord(flat % patch, span.channels, g.kernel_w);
                    ReferenceSum<T> sum;
                    for (int64_t window = 0; window < span.windows(); ++window)
                    {
                        const Indexing::WindowCoord at =
                            Indexing::window_coord(window, span.out_h, span.out_w);
                        const int64_t h_in = Indexing::gather_coord(at.h_o, g.stride_h, g.pad_top,
                                                                    tap.r, g.dilation_h);
                        const int64_t w_in = Indexing::gather_coord(at.w_o, g.stride_w, g.pad_left,
                                                                    tap.s, g.dilation_w);
                        if (!Indexing::in_extent(h_in, span.in_h) ||
                            !Indexing::in_extent(w_in, span.in_w))
                            continue;
                        sum.add(RW(dy[window * filters + f]) *
                                RW(in[Indexing::input_strides(span).offset(at.n, h_in, w_in,
                                                                           tap.c)]));
                    }
                    dweights[flat] = Kernels::narrow<T>(sum.value());
                }
            }

            /**
             * @brief Computes the gradient of a convolution's input from that of its output.
             * @param span The forward's layout; its `in_*` fields describe dx.
             * @param dy Dense `[batch, out_h, out_w, filters]`.
             * @param weights A dense `[filters, kernel_h, kernel_w, channels]` bank.
             * @param dx Every element is written, zero where no window reads the pixel.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            void convolution_backward(const Spatial::WindowSpan& span, int64_t filters, const T* dy,
                                      const T* weights, T* dx)
            {
                using RW = ReferenceAccumulator<T>;
                const Spatial::ConvGeometry& g = span.geometry;
                const int64_t patch = span.patch_elements();

                for (int64_t flat = 0; flat < span.input_elements(); ++flat)
                {
                    const Indexing::PixelCoord at =
                        Indexing::pixel_coord(flat, span.in_h, span.in_w, span.channels);
                    ReferenceSum<T> sum;
                    for (int64_t r = 0; r < g.kernel_h; ++r)
                    {
                        const int64_t h_o = Indexing::scatter_coord(
                            at.h, g.stride_h, g.pad_top, r, g.dilation_h, span.out_h);
                        for (int64_t s = 0; s < g.kernel_w; ++s)
                        {
                            const int64_t w_o = Indexing::scatter_coord(
                                at.w, g.stride_w, g.pad_left, s, g.dilation_w, span.out_w);
                            if (h_o < 0 || w_o < 0)
                                continue;
                            const int64_t window =
                                Indexing::window_row({at.n, h_o, w_o}, span.out_h, span.out_w);
                            const int64_t tap = (r * g.kernel_w + s) * span.channels + at.c;
                            for (int64_t f = 0; f < filters; ++f)
                                sum.add(RW(dy[window * filters + f]) *
                                        RW(weights[f * patch + tap]));
                        }
                    }
                    dx[Indexing::input_strides(span).offset(at.n, at.h, at.w, at.c)] =
                        Kernels::narrow<T>(sum.value());
                }
            }
        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
