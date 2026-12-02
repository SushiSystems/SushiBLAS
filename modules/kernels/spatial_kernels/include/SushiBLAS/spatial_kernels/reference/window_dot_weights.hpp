/**************************************************************************/
/* window_dot_weights.hpp                                                 */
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
 * @file window_dot_weights.hpp
 * @brief Defines the reference kernel of the weight gradient of the per-channel weighted window sum.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/narrow.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/reference/reference_accumulator.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            /**
             * @brief Sums, for each tap of each channel, every output gradient times the input element that tap read.
             * @param span The forward's layout; its `in_*` fields describe in and its `out_*` fields dy.
             * @param dweights The `[kernel_h, kernel_w, channels]` gradient; every element is written.
             * @see kernels/README.md
             */
            template<typename T>
            void window_dot_weights_backward(const Spatial::WindowSpan& span,
                                             const Spatial::TapSpan& taps, const T* dy,
                                             const T* in, T* dweights)
            {
                using RW = ReferenceAccumulator<T>;
                const Spatial::ConvGeometry& g = span.geometry;

                for (int64_t r = 0; r < g.kernel_h; ++r)
                {
                    for (int64_t s = 0; s < g.kernel_w; ++s)
                    {
                        for (int64_t c = 0; c < span.channels; ++c)
                        {
                            // The terms are added in ascending (n, h_o, w_o) order; see kernels/README.md.
                            ReferenceSum<T> sum;

                            for (int64_t n = 0; n < span.batch; ++n)
                            {
                                for (int64_t h_o = 0; h_o < span.out_h; ++h_o)
                                {
                                    const int64_t h_in = Indexing::gather_coord(h_o, g.stride_h, g.pad_top, r, g.dilation_h);
                                    if (!Indexing::in_extent(h_in, span.in_h))
                                        continue;

                                    for (int64_t w_o = 0; w_o < span.out_w; ++w_o)
                                    {
                                        const int64_t w_in = Indexing::gather_coord(w_o, g.stride_w, g.pad_left, s, g.dilation_w);
                                        if (!Indexing::in_extent(w_in, span.in_w))
                                            continue;

                                        sum.add(RW(dy[Indexing::output_strides(span).offset(n, h_o, w_o, c)])
                                                * RW(in[Indexing::input_strides(span).offset(n, h_in, w_in, c)]));
                                    }
                                }
                            }

                            dweights[Indexing::tap_offset(taps, {r, s, c})] =
                                Kernels::narrow<T>(sum.value());
                        }
                    }
                }
            }
        }
    }
}
