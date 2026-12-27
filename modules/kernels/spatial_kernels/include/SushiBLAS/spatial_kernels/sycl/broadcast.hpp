/**************************************************************************/
/* broadcast.hpp                                                          */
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
 * @file broadcast.hpp
 * @brief Defines the SYCL kernels of the three broadcast copies.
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
#include <SushiBLAS/launch/outer_groups.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/transpose_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Applies a per-channel scale and shift, one work-item per output element.
             * @param gamma_stride Elements between adjacent entries of @p gamma.
             * @param beta_stride Elements between adjacent entries of @p beta.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event channel_affine(sycl::queue& q, const Spatial::WindowSpan& span,
                                       const T* in, const T* gamma, const T* beta,
                                       int64_t gamma_stride, int64_t beta_stride, T* out,
                                       const std::vector<sycl::event>& deps)
            {
                const int64_t total = span.input_elements();
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const Indexing::Strides in_s = Indexing::input_strides(span);
                const Indexing::Strides out_s = Indexing::output_strides(span);
                const std::array<int64_t, 4> extents{span.batch, span.in_h, span.in_w,
                                                     span.channels};
                const auto source = Launch::strided_view<const T, 4>(
                    in, extents, {in_s.batch, in_s.row, in_s.col, in_s.channel});
                const auto scale = Launch::strided_view<const T, 4>(gamma, extents,
                                                                    {0, 0, 0, gamma_stride});
                const auto shift = Launch::strided_view<const T, 4>(beta, extents,
                                                                    {0, 0, 0, beta_stride});
                const auto target = Launch::strided_view<T, 4>(
                    out, extents, {out_s.batch, out_s.row, out_s.col, out_s.channel});

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::strided_map(handler, q, target,
                                        [](T value, T g, T b) { return value * g + b; },
                                        source, scale, shift);
                });
            }

            /**
             * @brief Spreads an `[N, C]` value over `[N, H, W, C]`, scaled.
             * @param in_batch_stride Elements between consecutive rows of @p in.
             * @param in_channel_stride Elements between consecutive entries of one row of @p in.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event broadcast_spatial(sycl::queue& q, const Spatial::WindowSpan& span,
                                          const T* in, int64_t in_batch_stride,
                                          int64_t in_channel_stride, T* out, T scale,
                                          const std::vector<sycl::event>& deps)
            {
                const int64_t total = span.output_elements();
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const Indexing::Strides out_s = Indexing::output_strides(span);
                const std::array<int64_t, 4> extents{span.batch, span.out_h, span.out_w,
                                                     span.channels};
                const auto source = Launch::strided_view<const T, 4>(
                    in, extents, {in_batch_stride, 0, 0, in_channel_stride});
                const auto target = Launch::strided_view<T, 4>(
                    out, extents, {out_s.batch, out_s.row, out_s.col, out_s.channel});
                const T factor = scale;

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::strided_map(handler, q, target,
                                        [factor](T value) { return value * factor; }, source);
                });
            }

            namespace Detail
            {
                /**
                 * @brief Copies every image through square local tiles, reading along the input's
                 *        adjacent axis and writing along the output's.
                 * @see kernels/README.md
                 */
                template<typename T>
                sycl::event transpose_images(sycl::queue& q, const Indexing::TransposePlan& plan,
                                             int64_t batch, const T* in, T* out,
                                             const std::vector<sycl::event>& deps)
                {
                    constexpr int K_TILE = Indexing::K_TRANSPOSE_TILE;
                    constexpr int K_ROWS = Indexing::K_TRANSPOSE_ROWS;
                    const Indexing::TransposePlan p = plan;
                    const std::size_t slow_tiles =
                        static_cast<std::size_t>(Indexing::tile_count(p.slow));
                    const std::size_t fast_tiles =
                        static_cast<std::size_t>(Indexing::tile_count(p.fast));
                    const sycl::range<3> global(static_cast<std::size_t>(batch),
                                                slow_tiles * K_ROWS, fast_tiles * K_TILE);
                    const sycl::range<3> local(1, K_ROWS, K_TILE);

                    return q.submit([&](sycl::handler& handler)
                    {
                        handler.depends_on(deps);

                        // One padding column keeps a column of the tile off a single bank.
                        const std::size_t tile_elements =
                            static_cast<std::size_t>(Indexing::tile_elements());
                        sycl::local_accessor<T, 1> tile(sycl::range<1>(tile_elements), handler);

                        handler.parallel_for(sycl::nd_range<3>(global, local),
                                             [=](sycl::nd_item<3> it)
                        {
                            const int64_t n = static_cast<int64_t>(it.get_group(0));
                            const int64_t slow0 = static_cast<int64_t>(it.get_group(1)) * K_TILE;
                            const int64_t fast0 = static_cast<int64_t>(it.get_group(2)) * K_TILE;
                            const int ty = static_cast<int>(it.get_local_id(1));
                            const int tx = static_cast<int>(it.get_local_id(2));
                            const T* image_in = in + n * p.in_batch;
                            T* image_out = out + n * p.out_batch;

                            for (int r = ty; r < K_TILE; r += K_ROWS)
                            {
                                const int64_t s = slow0 + r;
                                const int64_t f = fast0 + tx;
                                if (Indexing::tile_live(p, s, f))
                                    tile[Indexing::tile_slot(r, tx)] =
                                        image_in[Indexing::transpose_read_offset(p, s, f)];
                            }
                            sycl::group_barrier(it.get_group());

                            for (int r = ty; r < K_TILE; r += K_ROWS)
                            {
                                const int64_t s = slow0 + tx;
                                const int64_t f = fast0 + r;
                                if (Indexing::tile_live(p, s, f))
                                    image_out[Indexing::transpose_write_offset(p, s, f)] =
                                        tile[Indexing::tile_slot(tx, r)];
                            }
                        });
                    });
                }
            } // namespace Detail

            /**
             * @brief Copies a rank-4 tensor element by logical `(n, c, h, w)` position.
             * @see kernels/README.md
             */
            template<typename T>
            sycl::event layout_convert(sycl::queue& q, const Spatial::WindowSpan& span,
                                       const T* in, T* out, const std::vector<sycl::event>& deps)
            {
                const int64_t total = span.input_elements();
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                Indexing::TransposePlan plan;
                if (Indexing::transposes(span, plan))
                    return Launch::Detail::submit_in_batches(
                        span.batch, static_cast<int64_t>(Launch::Detail::K_MOST_OUTER_GROUPS), deps,
                        [&](int64_t first, int64_t images, const std::vector<sycl::event>& after)
                    {
                        return Detail::transpose_images(q, plan, images, in + first * plan.in_batch,
                                                        out + first * plan.out_batch, after);
                    });

                const Indexing::Strides in_s = Indexing::input_strides(span);
                const Indexing::Strides out_s = Indexing::output_strides(span);
                const std::array<int64_t, 4> extents{span.batch, span.in_h, span.in_w,
                                                     span.channels};
                const auto source = Launch::strided_view<const T, 4>(
                    in, extents, {in_s.batch, in_s.row, in_s.col, in_s.channel});
                const auto target = Launch::strided_view<T, 4>(
                    out, extents, {out_s.batch, out_s.row, out_s.col, out_s.channel});

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::strided_map(handler, q, target, [](T value) { return value; }, source);
                });
            }
        }
    }
}
