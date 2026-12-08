/**************************************************************************/
/* window_dot.hpp                                                         */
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
 * @file window_dot.hpp
 * @brief Defines the SYCL kernels of the per-channel weighted window sum and its input gradient.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_walk.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_kernel.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_combine.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Sums each channel's window weighted by that channel's taps; a tap outside the input adds nothing.
             * @param weights The `[kernel_h, kernel_w, channels]` taps, addressed through taps.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event window_dot(sycl::queue& q, const Spatial::WindowSpan& span,
                                   const Spatial::TapSpan& taps, const T* in, const T* weights,
                                   T* out, BatchRange entries, const std::vector<sycl::event>& deps)
            {
                return window_kernel(q, Indexing::GatherWalk(span),
                                     WindowDot<T>(in, Indexing::input_strides(span), weights, taps,
                                                  out, Indexing::output_strides(span)),
                                     entries, deps);
            }

            /**
             * @brief Runs window_dot over every batch entry.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event window_dot(sycl::queue& q, const Spatial::WindowSpan& span,
                                   const Spatial::TapSpan& taps, const T* in, const T* weights,
                                   T* out, const std::vector<sycl::event>& deps)
            {
                return window_dot<T>(q, span, taps, in, weights, out, BatchRange{0, span.batch}, deps);
            }

            /**
             * @brief Gathers onto each input element the output gradients of the windows that read it, each times its tap.
             * @param span The forward's layout; its `in_*` fields describe dx and its `out_*` fields dy.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event window_dot_backward(sycl::queue& q, const Spatial::WindowSpan& span,
                                            const Spatial::TapSpan& taps, const T* dy,
                                            const T* weights, T* dx, BatchRange entries,
                                            const std::vector<sycl::event>& deps)
            {
                return window_kernel(q, Indexing::ScatterWalk(span),
                                     WindowDot<T>(dy, Indexing::output_strides(span), weights, taps,
                                                  dx, Indexing::input_strides(span)),
                                     entries, deps);
            }

            /**
             * @brief Runs window_dot_backward over every batch entry.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event window_dot_backward(sycl::queue& q, const Spatial::WindowSpan& span,
                                            const Spatial::TapSpan& taps, const T* dy,
                                            const T* weights, T* dx,
                                            const std::vector<sycl::event>& deps)
            {
                return window_dot_backward<T>(q, span, taps, dy, weights, dx,
                                              BatchRange{0, span.batch}, deps);
            }
        }
    }
}
