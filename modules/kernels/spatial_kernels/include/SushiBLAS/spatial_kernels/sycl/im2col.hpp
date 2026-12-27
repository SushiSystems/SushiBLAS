/**************************************************************************/
/* im2col.hpp                                                             */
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
 * @file im2col.hpp
 * @brief Defines the SYCL kernel of im2col.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_index.hpp>
#include <SushiBLAS/spatial_kernels/im2col_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Gathers every window of an NHWC image into one row of a matrix.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event im2col(sycl::queue& q, const Spatial::WindowSpan& span,
                               const Spatial::ColumnSpan& cols,
                               const T* in, T* out, const std::vector<sycl::event>& deps)
            {
                const int64_t total = span.column_elements();
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                // The device closure captures values, never a host reference.
                const Spatial::ConvGeometry g = span.geometry;
                const int64_t in_h = span.in_h;
                const int64_t in_w = span.in_w;
                const Indexing::Strides in_s = Indexing::input_strides(span);
                const Spatial::ColumnSpan cols_span = cols;

                constexpr int K_WIDTH = Launch::K_VECTOR_WIDTH<T>;
                if constexpr (K_WIDTH > 1)
                {
                    const Device::Profile& profile = Device::profile_for(q);
                    const bool wide_ok =
                        Device::vector_width(profile, sizeof(T)) > 1 &&
                        (span.channels % K_WIDTH == 0) &&
                        in_s.channel == 1 &&
                        (in_s.col % K_WIDTH == 0) &&
                        (in_s.row % K_WIDTH == 0) &&
                        (in_s.batch % K_WIDTH == 0) &&
                        cols_span.element_stride == 1 &&
                        (cols_span.row_stride % K_WIDTH == 0) &&
                        Launch::is_vector_aligned(in) &&
                        Launch::is_vector_aligned(out);
                    if (wide_ok)
                    {
                        const int64_t ch_vec = span.channels / K_WIDTH;
                        const int64_t patch_vec = span.patch_elements() / K_WIDTH;
                        const int64_t vec_total = total / K_WIDTH;
                        const Indexing::Im2colSplit im2col_split = Indexing::Im2colSplit::make(
                            patch_vec, ch_vec, g.kernel_w, span.out_h, span.out_w, vec_total);
                        const int64_t in_batch_v = in_s.batch / K_WIDTH;
                        const int64_t in_row_v = in_s.row / K_WIDTH;
                        const int64_t in_col_v = in_s.col / K_WIDTH;
                        const int64_t out_row_v = cols_span.row_stride / K_WIDTH;

                        return q.submit([&](sycl::handler& handler)
                        {
                            handler.depends_on(deps);
                            Launch::indexed(handler, q, static_cast<std::size_t>(vec_total),
                                            [=](std::size_t flat)
                            {
                                const Indexing::Im2colCoord at =
                                    im2col_split.split(static_cast<int64_t>(flat));

                                const int64_t h_in = Indexing::gather_coord(
                                    at.window.h_o, g.stride_h, g.pad_top, at.tap.r, g.dilation_h);
                                const int64_t w_in = Indexing::gather_coord(
                                    at.window.w_o, g.stride_w, g.pad_left, at.tap.s, g.dilation_w);

                                const bool ok = Indexing::in_extent(h_in, in_h) &&
                                                Indexing::in_extent(w_in, in_w);
                                const std::size_t out_v =
                                    static_cast<std::size_t>(at.row * out_row_v + at.col);
                                if (ok)
                                {
                                    const std::size_t in_v = static_cast<std::size_t>(
                                        at.window.n * in_batch_v + h_in * in_row_v +
                                        w_in * in_col_v + at.tap.c);
                                    Launch::Detail::store_wide<T, K_WIDTH>(
                                        out, out_v, Launch::Detail::load_wide<T, K_WIDTH>(in, in_v));
                                }
                                else
                                {
                                    Launch::Detail::store_wide<T, K_WIDTH>(
                                        out, out_v, sycl::vec<T, K_WIDTH>(T(0)));
                                }
                            });
                        });
                    }
                }

                const Indexing::Im2colSplit im2col_split = Indexing::Im2colSplit::make(
                    span.patch_elements(), span.channels, g.kernel_w, span.out_h, span.out_w,
                    total);
                const std::size_t count = static_cast<std::size_t>(total);

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::indexed(handler, q, count, [=](std::size_t flat)
                    {
                        const Indexing::Im2colCoord at =
                            im2col_split.split(static_cast<int64_t>(flat));

                        const int64_t h_in = Indexing::gather_coord(
                            at.window.h_o, g.stride_h, g.pad_top, at.tap.r, g.dilation_h);
                        const int64_t w_in = Indexing::gather_coord(
                            at.window.w_o, g.stride_w, g.pad_left, at.tap.s, g.dilation_w);

                        const bool ok = Indexing::in_extent(h_in, in_h) &&
                                        Indexing::in_extent(w_in, in_w);

                        out[Indexing::column_offset(cols_span, at.row, at.col)] = ok
                            ? in[in_s.offset(at.window.n, h_in, w_in, at.tap.c)]
                            : T(0);
                    });
                });
            }
        }
    }
}
