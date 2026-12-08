/**************************************************************************/
/* pool_avg.hpp                                                           */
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
 * @file pool_avg.hpp
 * @brief Defines the SYCL kernels of average pooling and its gradient.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_index.hpp>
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
             * @brief Averages each window, dividing by the window's area.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_avg(sycl::queue& q, const Spatial::WindowSpan& span,
                                 const T* in, T* out, BatchRange entries,
                                 const std::vector<sycl::event>& deps)
            {
                const Accumulator<T> area = static_cast<Accumulator<T>>(Indexing::window_area(span.geometry));

                return window_kernel(q, Indexing::GatherWalk(span),
                                     WindowMean<T>(in, Indexing::input_strides(span), out,
                                                   Indexing::output_strides(span), area),
                                     entries, deps);
            }

            /**
             * @brief Runs pool_avg over every batch entry.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_avg(sycl::queue& q, const Spatial::WindowSpan& span,
                                 const T* in, T* out, const std::vector<sycl::event>& deps)
            {
                return pool_avg<T>(q, span, in, out, BatchRange{0, span.batch}, deps);
            }

            /**
             * @brief Spreads each output gradient evenly over the window it came from.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_avg_backward(sycl::queue& q, const Spatial::WindowSpan& span,
                                          const T* dy, T* dx, BatchRange entries,
                                          const std::vector<sycl::event>& deps)
            {
                const Accumulator<T> area = static_cast<Accumulator<T>>(Indexing::window_area(span.geometry));

                return window_kernel(q, Indexing::ScatterWalk(span),
                                     WindowScaledSum<T>(dy, Indexing::output_strides(span), dx,
                                                        Indexing::input_strides(span), area),
                                     entries, deps);
            }

            /**
             * @brief Runs pool_avg_backward over every batch entry.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_avg_backward(sycl::queue& q, const Spatial::WindowSpan& span,
                                          const T* dy, T* dx, const std::vector<sycl::event>& deps)
            {
                return pool_avg_backward<T>(q, span, dy, dx, BatchRange{0, span.batch}, deps);
            }
        }
    }
}
