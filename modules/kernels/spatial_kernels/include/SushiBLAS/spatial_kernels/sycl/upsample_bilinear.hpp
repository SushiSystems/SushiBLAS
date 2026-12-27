/**************************************************************************/
/* upsample_bilinear.hpp                                                  */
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
 * @file upsample_bilinear.hpp
 * @brief Defines the SYCL kernels of bilinear upsampling and its gradient.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/coordinate_split.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/bilinear_taps.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Interpolates each output pixel from the four input pixels around its centre.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            sycl::event upsample_bilinear(sycl::queue& q, const Spatial::WindowSpan& span,
                                          int64_t scale_h, int64_t scale_w,
                                          const T* in, T* out, const std::vector<sycl::event>& deps)
            {
                using A = Accumulator<T>;

                const int64_t total = span.output_elements();
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const int64_t channels = span.channels;
                const int64_t in_h = span.in_h;
                const int64_t in_w = span.in_w;
                const int64_t out_h = span.out_h;
                const int64_t out_w = span.out_w;
                const Indexing::Strides in_s = Indexing::input_strides(span);
                const Indexing::Strides out_s = Indexing::output_strides(span);
                const Bilinear::BilinearScale<A> sc_h = Bilinear::BilinearScale<A>::make(scale_h);
                const Bilinear::BilinearScale<A> sc_w = Bilinear::BilinearScale<A>::make(scale_w);

                constexpr int K_WIDTH = Launch::K_VECTOR_WIDTH<T>;
                if constexpr (K_WIDTH > 1)
                {
                    const Device::Profile& profile = Device::profile_for(q);
                    const bool wide_ok =
                        Device::vector_width(profile, sizeof(T)) > 1 &&
                        (channels % K_WIDTH == 0) &&
                        in_s.channel == 1 && out_s.channel == 1 &&
                        (in_s.col % K_WIDTH == 0) && (in_s.row % K_WIDTH == 0) &&
                        (in_s.batch % K_WIDTH == 0) &&
                        (out_s.col % K_WIDTH == 0) && (out_s.row % K_WIDTH == 0) &&
                        (out_s.batch % K_WIDTH == 0) &&
                        Launch::is_vector_aligned(in) &&
                        Launch::is_vector_aligned(out);
                    if (wide_ok)
                    {
                        const int64_t ch_vec = channels / K_WIDTH;
                        const Launch::CoordinateSplit<4> split({span.batch, out_h, out_w, ch_vec});
                        const int64_t in_b_v = in_s.batch / K_WIDTH;
                        const int64_t in_r_v = in_s.row / K_WIDTH;
                        const int64_t in_c_v = in_s.col / K_WIDTH;
                        const int64_t out_b_v = out_s.batch / K_WIDTH;
                        const int64_t out_r_v = out_s.row / K_WIDTH;
                        const int64_t out_c_v = out_s.col / K_WIDTH;

                        return q.submit([&](sycl::handler& handler)
                        {
                            handler.depends_on(deps);
                            Launch::indexed(handler, q,
                                            static_cast<std::size_t>(total / K_WIDTH),
                                            [=](std::size_t flat)
                            {
                                const auto at = split.split(static_cast<int64_t>(flat));
                                const int64_t n = at[0];
                                const int64_t h_o = at[1];
                                const int64_t w_o = at[2];
                                const int64_t cv = at[3];

                                const Bilinear::Tap<A> rt = Bilinear::tap_fast<A>(h_o, sc_h, in_h);
                                const Bilinear::Tap<A> ct = Bilinear::tap_fast<A>(w_o, sc_w, in_w);
                                const int64_t base_v = n * in_b_v + cv;

                                const sycl::vec<T, K_WIDTH> va =
                                    Launch::Detail::load_wide<T, K_WIDTH>(
                                        in, static_cast<std::size_t>(
                                                base_v + rt.low * in_r_v + ct.low * in_c_v));
                                const sycl::vec<T, K_WIDTH> vb =
                                    Launch::Detail::load_wide<T, K_WIDTH>(
                                        in, static_cast<std::size_t>(
                                                base_v + rt.low * in_r_v + ct.high * in_c_v));
                                const sycl::vec<T, K_WIDTH> vc =
                                    Launch::Detail::load_wide<T, K_WIDTH>(
                                        in, static_cast<std::size_t>(
                                                base_v + rt.high * in_r_v + ct.low * in_c_v));
                                const sycl::vec<T, K_WIDTH> vd =
                                    Launch::Detail::load_wide<T, K_WIDTH>(
                                        in, static_cast<std::size_t>(
                                                base_v + rt.high * in_r_v + ct.high * in_c_v));

                                sycl::vec<T, K_WIDTH> result;
                                #pragma unroll
                                for (int l = 0; l < K_WIDTH; ++l)
                                {
                                    const A top = Bilinear::blend(A(va[l]), A(vb[l]), ct.weight);
                                    const A bot = Bilinear::blend(A(vc[l]), A(vd[l]), ct.weight);
                                    result[l] = static_cast<T>(Bilinear::blend(top, bot, rt.weight));
                                }

                                const std::size_t out_v = static_cast<std::size_t>(
                                    n * out_b_v + h_o * out_r_v + w_o * out_c_v + cv);
                                Launch::Detail::store_wide<T, K_WIDTH>(out, out_v, result);
                            });
                        });
                    }
                }

                const Launch::CoordinateSplit<4> split({span.batch, out_h, out_w, channels});
                const std::size_t count = static_cast<std::size_t>(total);

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::indexed(handler, q, count, [=](std::size_t flat)
                    {
                        const auto at = split.split(static_cast<int64_t>(flat));
                        const int64_t n = at[0];
                        const int64_t h_o = at[1];
                        const int64_t w_o = at[2];
                        const int64_t c = at[3];

                        const A value = Bilinear::sample<T>(
                            in + in_s.offset(n, 0, 0, c), in_s.row, in_s.col,
                            Bilinear::tap_fast<A>(h_o, sc_h, in_h),
                            Bilinear::tap_fast<A>(w_o, sc_w, in_w));

                        out[out_s.offset(n, h_o, w_o, c)] = static_cast<T>(value);
                    });
                });
            }

            namespace Detail
            {
                /**
                 * @brief Runs 128-bit channel-vectorized bilinear backward with compile-time
                 *        unrolled column weights so weights remain in registers with zero stack.
                 */
                template<typename T, int K_WIDTH, int K_MAX_TAPS>
                [[nodiscard]] sycl::event upsample_bilinear_backward_wide_fixed(
                    sycl::queue& q, const Spatial::WindowSpan& span,
                    const Bilinear::BilinearScale<Accumulator<T>>& sc_h,
                    const Bilinear::BilinearScale<Accumulator<T>>& sc_w,
                    const Indexing::Strides& in_s, const Indexing::Strides& out_s,
                    const T* dy, T* dx, const std::vector<sycl::event>& deps)
                {
                    using A = Accumulator<T>;

                    const int64_t in_h = span.in_h;
                    const int64_t in_w = span.in_w;
                    const int64_t out_h = span.out_h;
                    const int64_t out_w = span.out_w;
                    const int64_t total = span.input_elements();
                    const int64_t ch_vec = span.channels / K_WIDTH;
                    const Launch::CoordinateSplit<4> split({span.batch, in_h, in_w, ch_vec});
                    const int64_t in_b_v = in_s.batch / K_WIDTH;
                    const int64_t in_r_v = in_s.row / K_WIDTH;
                    const int64_t in_c_v = in_s.col / K_WIDTH;
                    const int64_t out_b_v = out_s.batch / K_WIDTH;
                    const int64_t out_r_v = out_s.row / K_WIDTH;
                    const int64_t out_c_v = out_s.col / K_WIDTH;

                    return q.submit([&](sycl::handler& handler)
                    {
                        handler.depends_on(deps);
                        Launch::indexed(handler, q, static_cast<std::size_t>(total / K_WIDTH),
                                        [=](std::size_t flat)
                        {
                            const auto at = split.split(static_cast<int64_t>(flat));
                            const int64_t n = at[0];
                            const int64_t h = at[1];
                            const int64_t w = at[2];
                            const int64_t cv = at[3];

                            const int64_t h_first = Bilinear::first_active_output(h, sc_h.scale);
                            const int64_t h_end =
                                (h == in_h - 1) ? out_h
                                                : Bilinear::end_active_output(h, sc_h.scale, out_h);
                            const int64_t w_first = Bilinear::first_active_output(w, sc_w.scale);
                            const int64_t w_end =
                                (w == in_w - 1) ? out_w
                                                : Bilinear::end_active_output(w, sc_w.scale, out_w);
                            const int64_t w_count = w_end - w_first;
                            const int64_t dy_base_v = n * out_b_v + cv;

                            A col_weights[K_MAX_TAPS];
                            #pragma unroll
                            for (int wi = 0; wi < K_MAX_TAPS; ++wi)
                                col_weights[wi] =
                                    (wi < w_count)
                                        ? Bilinear::axis_weight(
                                              Bilinear::tap_fast<A>(w_first + wi, sc_w, in_w), w)
                                        : A(0);

                            A total_vec[K_WIDTH];
                            #pragma unroll
                            for (int l = 0; l < K_WIDTH; ++l)
                                total_vec[l] = A(0);

                            for (int64_t h_o = h_first; h_o < h_end; ++h_o)
                            {
                                const A row_weight = Bilinear::axis_weight(
                                    Bilinear::tap_fast<A>(h_o, sc_h, in_h), h);
                                if (row_weight == A(0))
                                    continue;

                                const int64_t row_v = dy_base_v + h_o * out_r_v;
                                A row_sum[K_WIDTH];
                                #pragma unroll
                                for (int l = 0; l < K_WIDTH; ++l)
                                    row_sum[l] = A(0);

                                #pragma unroll
                                for (int wi = 0; wi < K_MAX_TAPS; ++wi)
                                {
                                    const A cw = col_weights[wi];
                                    if (cw != A(0))
                                    {
                                        const sycl::vec<T, K_WIDTH> gv =
                                            Launch::Detail::load_wide<T, K_WIDTH>(
                                                dy, static_cast<std::size_t>(
                                                        row_v + (w_first + wi) * out_c_v));
                                        #pragma unroll
                                        for (int l = 0; l < K_WIDTH; ++l)
                                            row_sum[l] += A(gv[l]) * cw;
                                    }
                                }
                                #pragma unroll
                                for (int l = 0; l < K_WIDTH; ++l)
                                    total_vec[l] += row_weight * row_sum[l];
                            }

                            sycl::vec<T, K_WIDTH> out_vec;
                            #pragma unroll
                            for (int l = 0; l < K_WIDTH; ++l)
                                out_vec[l] = static_cast<T>(total_vec[l]);
                            const std::size_t dst_v = static_cast<std::size_t>(
                                n * in_b_v + h * in_r_v + w * in_c_v + cv);
                            Launch::Detail::store_wide<T, K_WIDTH>(dx, dst_v, out_vec);
                        });
                    });
                }
            } // namespace Detail

            /**
             * @brief Sums onto each input pixel the output gradients it contributed to, by its weights.
             * @see modules/kernels/spatial_kernels/README.md
             */
            template<typename T>
            sycl::event upsample_bilinear_backward(sycl::queue& q, const Spatial::WindowSpan& span,
                                                   int64_t scale_h, int64_t scale_w,
                                                   const T* dy, T* dx,
                                                   const std::vector<sycl::event>& deps)
            {
                using A = Accumulator<T>;

                const int64_t total = span.input_elements();
                if (total <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const int64_t channels = span.channels;
                const int64_t in_h = span.in_h;
                const int64_t in_w = span.in_w;
                const int64_t out_h = span.out_h;
                const int64_t out_w = span.out_w;
                const Indexing::Strides in_s = Indexing::input_strides(span);
                const Indexing::Strides out_s = Indexing::output_strides(span);
                const Bilinear::BilinearScale<A> sc_h = Bilinear::BilinearScale<A>::make(scale_h);
                const Bilinear::BilinearScale<A> sc_w = Bilinear::BilinearScale<A>::make(scale_w);

                constexpr int64_t K_MAX_HOISTED_TAPS = 16;
                constexpr int K_WIDTH = Launch::K_VECTOR_WIDTH<T>;
                if constexpr (K_WIDTH > 1)
                {
                    const Device::Profile& profile = Device::profile_for(q);
                    const bool wide_ok =
                        Device::vector_width(profile, sizeof(T)) > 1 &&
                        (channels % K_WIDTH == 0) &&
                        in_s.channel == 1 && out_s.channel == 1 &&
                        (in_s.col % K_WIDTH == 0) && (in_s.row % K_WIDTH == 0) &&
                        (in_s.batch % K_WIDTH == 0) &&
                        (out_s.col % K_WIDTH == 0) && (out_s.row % K_WIDTH == 0) &&
                        (out_s.batch % K_WIDTH == 0) &&
                        Launch::is_vector_aligned(dy) &&
                        Launch::is_vector_aligned(dx);
                    if (wide_ok)
                    {
                        if (scale_w <= 2 && out_w == in_w * scale_w)
                            return Detail::upsample_bilinear_backward_wide_fixed<T, K_WIDTH, 4>(
                                q, span, sc_h, sc_w, in_s, out_s, dy, dx, deps);
                        if (scale_w <= 4 && out_w == in_w * scale_w)
                            return Detail::upsample_bilinear_backward_wide_fixed<T, K_WIDTH, 8>(
                                q, span, sc_h, sc_w, in_s, out_s, dy, dx, deps);

                        const int64_t ch_vec = channels / K_WIDTH;
                        const Launch::CoordinateSplit<4> split({span.batch, in_h, in_w, ch_vec});
                        const int64_t in_b_v = in_s.batch / K_WIDTH;
                        const int64_t in_r_v = in_s.row / K_WIDTH;
                        const int64_t in_c_v = in_s.col / K_WIDTH;
                        const int64_t out_b_v = out_s.batch / K_WIDTH;
                        const int64_t out_r_v = out_s.row / K_WIDTH;
                        const int64_t out_c_v = out_s.col / K_WIDTH;

                        return q.submit([&](sycl::handler& handler)
                        {
                            handler.depends_on(deps);
                            Launch::indexed(handler, q,
                                            static_cast<std::size_t>(total / K_WIDTH),
                                            [=](std::size_t flat)
                            {
                                const auto at = split.split(static_cast<int64_t>(flat));
                                const int64_t n = at[0];
                                const int64_t h = at[1];
                                const int64_t w = at[2];
                                const int64_t cv = at[3];

                                const int64_t h_first = Bilinear::first_active_output(h, sc_h.scale);
                                const int64_t h_end =
                                    (h == in_h - 1) ? out_h
                                                    : Bilinear::end_active_output(h, sc_h.scale, out_h);
                                const int64_t w_first = Bilinear::first_active_output(w, sc_w.scale);
                                const int64_t w_end =
                                    (w == in_w - 1) ? out_w
                                                    : Bilinear::end_active_output(w, sc_w.scale, out_w);
                                const int64_t dy_base_v = n * out_b_v + cv;

                                A total_vec[K_WIDTH];
                                #pragma unroll
                                for (int l = 0; l < K_WIDTH; ++l)
                                    total_vec[l] = A(0);

                                const int64_t w_count = w_end - w_first;
                                if (w_count <= K_MAX_HOISTED_TAPS)
                                {
                                    A col_weights[K_MAX_HOISTED_TAPS];
                                    for (int64_t wi = 0; wi < w_count; ++wi)
                                        col_weights[wi] = Bilinear::axis_weight(
                                            Bilinear::tap_fast<A>(w_first + wi, sc_w, in_w), w);

                                    for (int64_t h_o = h_first; h_o < h_end; ++h_o)
                                    {
                                        const A row_weight = Bilinear::axis_weight(
                                            Bilinear::tap_fast<A>(h_o, sc_h, in_h), h);
                                        if (row_weight == A(0))
                                            continue;

                                        const int64_t row_v = dy_base_v + h_o * out_r_v;
                                        A row_sum[K_WIDTH];
                                        #pragma unroll
                                        for (int l = 0; l < K_WIDTH; ++l)
                                            row_sum[l] = A(0);

                                        for (int64_t wi = 0; wi < w_count; ++wi)
                                        {
                                            const A cw = col_weights[wi];
                                            if (cw == A(0))
                                                continue;
                                            const sycl::vec<T, K_WIDTH> gv =
                                                Launch::Detail::load_wide<T, K_WIDTH>(
                                                    dy, static_cast<std::size_t>(
                                                            row_v + (w_first + wi) * out_c_v));
                                            #pragma unroll
                                            for (int l = 0; l < K_WIDTH; ++l)
                                                row_sum[l] += A(gv[l]) * cw;
                                        }
                                        #pragma unroll
                                        for (int l = 0; l < K_WIDTH; ++l)
                                            total_vec[l] += row_weight * row_sum[l];
                                    }
                                }
                                else
                                {
                                    for (int64_t h_o = h_first; h_o < h_end; ++h_o)
                                    {
                                        const A row_weight = Bilinear::axis_weight(
                                            Bilinear::tap_fast<A>(h_o, sc_h, in_h), h);
                                        if (row_weight == A(0))
                                            continue;

                                        const int64_t row_v = dy_base_v + h_o * out_r_v;
                                        A row_sum[K_WIDTH];
                                        #pragma unroll
                                        for (int l = 0; l < K_WIDTH; ++l)
                                            row_sum[l] = A(0);

                                        for (int64_t w_o = w_first; w_o < w_end; ++w_o)
                                        {
                                            const A cw = Bilinear::axis_weight(
                                                Bilinear::tap_fast<A>(w_o, sc_w, in_w), w);
                                            if (cw == A(0))
                                                continue;
                                            const sycl::vec<T, K_WIDTH> gv =
                                                Launch::Detail::load_wide<T, K_WIDTH>(
                                                    dy, static_cast<std::size_t>(
                                                            row_v + w_o * out_c_v));
                                            #pragma unroll
                                            for (int l = 0; l < K_WIDTH; ++l)
                                                row_sum[l] += A(gv[l]) * cw;
                                        }
                                        #pragma unroll
                                        for (int l = 0; l < K_WIDTH; ++l)
                                            total_vec[l] += row_weight * row_sum[l];
                                    }
                                }

                                sycl::vec<T, K_WIDTH> out_vec;
                                #pragma unroll
                                for (int l = 0; l < K_WIDTH; ++l)
                                    out_vec[l] = static_cast<T>(total_vec[l]);
                                const std::size_t dst_v = static_cast<std::size_t>(
                                    n * in_b_v + h * in_r_v + w * in_c_v + cv);
                                Launch::Detail::store_wide<T, K_WIDTH>(dx, dst_v, out_vec);
                            });
                        });
                    }
                }

                const Launch::CoordinateSplit<4> split({span.batch, in_h, in_w, channels});
                const std::size_t count = static_cast<std::size_t>(total);

                return q.submit([&](sycl::handler& handler)
                {
                    handler.depends_on(deps);
                    Launch::indexed(handler, q, count, [=](std::size_t flat)
                    {
                        const auto at = split.split(static_cast<int64_t>(flat));
                        const int64_t n = at[0];
                        const int64_t h = at[1];
                        const int64_t w = at[2];
                        const int64_t c = at[3];

                        const int64_t h_first = Bilinear::first_active_output(h, sc_h.scale);
                        const int64_t h_end =
                            (h == in_h - 1) ? out_h
                                            : Bilinear::end_active_output(h, sc_h.scale, out_h);
                        const int64_t w_first = Bilinear::first_active_output(w, sc_w.scale);
                        const int64_t w_end =
                            (w == in_w - 1) ? out_w
                                            : Bilinear::end_active_output(w, sc_w.scale, out_w);
                        const T* dy_base = dy + out_s.offset(n, 0, 0, c);

                        Accumulator<T> total_value = Accumulator<T>(0);

                        const int64_t w_count = w_end - w_first;
                        if (w_count <= K_MAX_HOISTED_TAPS)
                        {
                            A col_weights[K_MAX_HOISTED_TAPS];
                            for (int64_t wi = 0; wi < w_count; ++wi)
                                col_weights[wi] = Bilinear::axis_weight(
                                    Bilinear::tap_fast<A>(w_first + wi, sc_w, in_w), w);

                            for (int64_t h_o = h_first; h_o < h_end; ++h_o)
                            {
                                const A row_weight = Bilinear::axis_weight(
                                    Bilinear::tap_fast<A>(h_o, sc_h, in_h), h);
                                if (row_weight == A(0))
                                    continue;

                                const T* dy_row = dy_base + h_o * out_s.row;
                                A row_sum = A(0);
                                for (int64_t wi = 0; wi < w_count; ++wi)
                                {
                                    const A col_weight = col_weights[wi];
                                    if (col_weight == A(0))
                                        continue;
                                    row_sum += A(dy_row[(w_first + wi) * out_s.col]) * col_weight;
                                }
                                total_value += row_weight * row_sum;
                            }
                        }
                        else
                        {
                            for (int64_t h_o = h_first; h_o < h_end; ++h_o)
                            {
                                const A row_weight = Bilinear::axis_weight(
                                    Bilinear::tap_fast<A>(h_o, sc_h, in_h), h);
                                if (row_weight == A(0))
                                    continue;

                                const T* dy_row = dy_base + h_o * out_s.row;
                                A row_sum = A(0);
                                for (int64_t w_o = w_first; w_o < w_end; ++w_o)
                                {
                                    const A col_weight = Bilinear::axis_weight(
                                        Bilinear::tap_fast<A>(w_o, sc_w, in_w), w);
                                    if (col_weight == A(0))
                                        continue;

                                    row_sum += A(dy_row[w_o * out_s.col]) * col_weight;
                                }
                                total_value += row_weight * row_sum;
                            }
                        }

                        dx[in_s.offset(n, h, w, c)] = static_cast<T>(total_value);
                    });
                });
            }
        }
    }
}
