/**************************************************************************/
/* pool_max.hpp                                                           */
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
 * @file pool_max.hpp
 * @brief Defines the SYCL kernels of max pooling and its gradient.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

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
             * @brief Takes each window's maximum, or its first NaN, and records where it came from.
             * @param indices The argmax buffer's first element; laid out exactly like @p out.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_max(sycl::queue& q, const Spatial::WindowSpan& span,
                                 const T* in, T* out, int64_t* indices, BatchRange entries,
                                 const std::vector<sycl::event>& deps)
            {
                return window_kernel(q, Indexing::GatherWalk(span),
                                     WindowArgMax<T>(span, in, out, indices), entries, deps);
            }

            /**
             * @brief Runs pool_max over every batch entry.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_max(sycl::queue& q, const Spatial::WindowSpan& span,
                                 const T* in, T* out, int64_t* indices,
                                 const std::vector<sycl::event>& deps)
            {
                return pool_max<T>(q, span, in, out, indices, BatchRange{0, span.batch}, deps);
            }

            /**
             * @brief Routes each output gradient back to the element it was taken from.
             * @param indices The argmax buffer `pool_max` wrote.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_max_backward(sycl::queue& q, const Spatial::WindowSpan& span,
                                          const T* dy, const int64_t* indices, T* dx,
                                          BatchRange entries, const std::vector<sycl::event>& deps)
            {
                return window_kernel(q, Indexing::ScatterWalk(span),
                                     WindowRoutedSum<T>(span, dy, indices, dx), entries, deps);
            }

            /**
             * @brief Runs pool_max_backward over every batch entry.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event pool_max_backward(sycl::queue& q, const Spatial::WindowSpan& span,
                                          const T* dy, const int64_t* indices, T* dx,
                                          const std::vector<sycl::event>& deps)
            {
                return pool_max_backward<T>(q, span, dy, indices, dx, BatchRange{0, span.batch}, deps);
            }
        }
    }
}
