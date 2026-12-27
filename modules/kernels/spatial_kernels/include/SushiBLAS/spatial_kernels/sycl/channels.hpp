/**************************************************************************/
/* channels.hpp                                                           */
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
 * @file channels.hpp
 * @brief Defines the SYCL kernel that copies a run of channels.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <vector>
#include <cstdint>
#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/strided_map.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Copies a run of channels from one image into another.
             * @param count How many channels to copy; it is not either tensor's channel count.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event copy_channel_range(sycl::queue& q, const Spatial::WindowSpan& span,
                                           int64_t src_channel_offset, int64_t dst_channel_offset,
                                           int64_t count, const T* in, T* out,
                                           const std::vector<sycl::event>& deps)
            {
                if (count <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const int64_t total = span.batch * span.in_h * span.in_w * count;
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const Indexing::Strides in_s = Indexing::input_strides(span);
                const Indexing::Strides out_s = Indexing::output_strides(span);

                // The channel slot of the run plays the part of the channel: count is its extent.
                const std::array<int64_t, 4> extents{span.batch, span.in_h, span.in_w, count};
                const auto source = Launch::strided_view<const T, 4>(
                    in + src_channel_offset * in_s.channel, extents,
                    {in_s.batch, in_s.row, in_s.col, in_s.channel});
                const auto target = Launch::strided_view<T, 4>(
                    out + dst_channel_offset * out_s.channel, extents,
                    {out_s.batch, out_s.row, out_s.col, out_s.channel});

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::strided_map(handler, q, target, [](T value) { return value; }, source);
                });
            }
        }
    }
}
