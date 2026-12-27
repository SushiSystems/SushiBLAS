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
 * @brief Defines the SYCL kernel of the weight gradient of the per-channel weighted window sum.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>
#include <cstddef>
#include <limits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Returns the half-open valid output range `[begin, end)` for one spatial tap axis. */
                struct ValidTapAxis
                {
                    int64_t begin = 0; /**< First valid output coordinate. */
                    int64_t end = 0;   /**< One past the last valid output coordinate. */
                };

                /** @brief Computes `[begin, end)` where `0 <= o * stride + origin < in_extent`. */
                [[nodiscard]] inline constexpr ValidTapAxis valid_tap_axis(
                    int64_t origin, int64_t stride, int64_t in_extent,
                    int64_t out_extent) noexcept
                {
                    if (stride <= 0 || in_extent <= 0 || out_extent <= 0)
                        return ValidTapAxis{0, 0};

                    int64_t begin = 0;
                    if (origin < 0)
                        begin = (-origin + stride - 1) / stride;

                    int64_t end = 0;
                    if (in_extent > origin)
                        end = (in_extent - origin + stride - 1) / stride;
                    if (end > out_extent)
                        end = out_extent;
                    if (begin >= end)
                        return ValidTapAxis{0, 0};
                    return ValidTapAxis{begin, end};
                }

                /**
                 * @brief Reads the terms of one tap's gradient: an output gradient times the input element the tap read.
                 * @tparam W The type a term is formed in: Accumulator of the element type.
                 * @see kernels/README.md
                 */
                template<typename T, typename W>
                class TapGradientCursor final
                {
                    public:
                        /**
                         * @brief Binds the cursor to one tap of one channel.
                         * @param row_origin The input row the tap reads for output row 0: `r * dilation_h - pad_top`.
                         * @param col_origin The input column the tap reads for output column 0.
                         */
                        TapGradientCursor(const Spatial::WindowSpan& span, const T* dy, const T* in,
                                          int64_t row_origin, int64_t col_origin, int64_t channel)
                            : span_(span), dy_(dy), in_(in), row_origin_(row_origin),
                              col_origin_(col_origin), channel_(channel)
                        {

                        }

                        /** @brief Returns term k, where k is the flat `(n, h_o, w_o)` window index; zero for a tap outside the input. */
                        [[nodiscard]] W operator()(std::size_t k) const
                        {
                            const int64_t i = static_cast<int64_t>(k);
                            const Indexing::WindowCoord at =
                                Indexing::window_coord(i, span_.out_h, span_.out_w);

                            const int64_t h_in = Indexing::origin_coord(
                                at.h_o, span_.geometry.stride_h, row_origin_);
                            const int64_t w_in = Indexing::origin_coord(
                                at.w_o, span_.geometry.stride_w, col_origin_);
                            if (!Indexing::in_extent(h_in, span_.in_h) ||
                                !Indexing::in_extent(w_in, span_.in_w))
                                return W(0);

                            const Indexing::Strides out_s = Indexing::output_strides(span_);
                            const Indexing::Strides in_s = Indexing::input_strides(span_);
                            return W(dy_[out_s.offset(at.n, at.h_o, at.w_o, channel_)])
                                 * W(in_[in_s.offset(at.n, h_in, w_in, channel_)]);
                        }

                    private:
                        /// @brief The forward's layout.
                        Spatial::WindowSpan span_;

                        /// @brief The output gradient's first element.
                        const T* dy_;

                        /// @brief The forward input's first element.
                        const T* in_;

                        /// @brief The input row the tap reads for output row 0.
                        int64_t row_origin_;

                        /// @brief The input column the tap reads for output column 0.
                        int64_t col_origin_;

                        /// @brief The channel the tap belongs to.
                        int64_t channel_;
                };

                /**
                 * @brief Opens the taps of a `[kernel_h, kernel_w, channels]` gradient for Reduce::reduce_segments.
                 * @see kernels/README.md
                 */
                template<typename T, typename W>
                class TapGradientOpen final
                {
                    public:
                        /** @brief Binds the opener to the forward's layout and its two read operands. */
                        TapGradientOpen(const Spatial::WindowSpan& span, const T* dy, const T* in)
                            : span_(span), dy_(dy), in_(in)
                        {

                        }

                        /** @brief Returns the cursor of segment `(r * kernel_w + s) * channels + c`. */
                        [[nodiscard]] TapGradientCursor<T, W> operator()(std::size_t segment) const
                        {
                            const int64_t flat = static_cast<int64_t>(segment);
                            const Indexing::TapCoord tap = Indexing::tap_coord(
                                flat, span_.channels, span_.geometry.kernel_w);

                            return TapGradientCursor<T, W>(
                                span_, dy_, in_,
                                Indexing::window_origin(tap.r, span_.geometry.dilation_h,
                                                        span_.geometry.pad_top),
                                Indexing::window_origin(tap.s, span_.geometry.dilation_w,
                                                        span_.geometry.pad_left),
                                tap.c);
                        }

                    private:
                        /// @brief The forward's layout.
                        Spatial::WindowSpan span_;

                        /// @brief The output gradient's first element.
                        const T* dy_;

                        /// @brief The forward input's first element.
                        const T* in_;
                };

                /**
                 * @brief Stores one tap's gradient into a `[kernel_h, kernel_w, channels]` tensor.
                 * @see kernels/README.md
                 */
                template<typename T, typename W>
                class TapGradientStore final
                {
                    public:
                        /** @brief Binds the store to the gradient tensor and its addressing. */
                        TapGradientStore(const Spatial::WindowSpan& span, const Spatial::TapSpan& taps,
                                         T* dweights)
                            : channels_(span.channels), kernel_w_(span.geometry.kernel_w),
                              taps_(taps), dweights_(dweights)
                        {

                        }

                        /** @brief Writes value, narrowed to T, to the element of segment `(r * kernel_w + s) * channels + c`. */
                        void operator()(std::size_t segment, W value) const
                        {
                            const int64_t flat = static_cast<int64_t>(segment);
                            const Indexing::TapCoord tap =
                                Indexing::tap_coord(flat, channels_, kernel_w_);

                            dweights_[Indexing::tap_offset(taps_, tap)] = static_cast<T>(value);
                        }

                    private:
                        /// @brief The channel count.
                        int64_t channels_;

                        /// @brief The window's width in taps.
                        int64_t kernel_w_;

                        /// @brief How the gradient tensor is addressed.
                        Spatial::TapSpan taps_;

                        /// @brief The gradient tensor's first element.
                        T* dweights_;
                };
            } // namespace Detail

            /**
             * @brief Sums, for each tap of each channel, every output gradient times the input element that tap read.
             * @param span The forward's layout; its `in_*` fields describe in and its `out_*` fields dy.
             * @param geometry The launch shape, normally Reduce::plan_axis over `span.patch_elements()` folds of `span.windows()` terms.
             * @param dweights The `[kernel_h, kernel_w, channels]` gradient; every element is written.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event window_dot_weights_backward(
                sycl::queue& q, const Spatial::WindowSpan& span, const Spatial::TapSpan& taps,
                const Reduce::AxisPlan& geometry, const T* dy, const T* in, T* dweights,
                const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const int64_t segments = span.patch_elements();
                if (segments <= 0)
                    return Launch::Detail::submit_nothing(q, deps);

                const Device::Profile& profile = Device::profile_for(q);
                const Indexing::Strides in_s = Indexing::input_strides(span);
                const Indexing::Strides out_s = Indexing::output_strides(span);

                // Coalesced 2D channel-sector GPU kernel: one 32-byte L2 sector per channel strip.
                constexpr int64_t K_CH_TILE = (sizeof(T) >= 8) ? 4 : 8;
                constexpr std::size_t K_WG_SIZE = 256;
                constexpr int64_t K_SP_LANES = static_cast<int64_t>(K_WG_SIZE) / K_CH_TILE;
                const bool coalesced_gpu =
                    !profile.is_cpu &&
                    profile.max_work_group_size >= K_WG_SIZE &&
                    in_s.channel == 1 && out_s.channel == 1 &&
                    span.batch > 0 && span.out_h > 0 && span.out_w > 0 &&
                    span.geometry.kernel_h > 0 && span.geometry.kernel_w > 0;

                if (coalesced_gpu)
                {
                    const int64_t kernel_w = span.geometry.kernel_w;
                    const int64_t tap_count = span.geometry.kernel_h * kernel_w;
                    const int64_t ch_tiles = (span.channels + K_CH_TILE - 1) / K_CH_TILE;
                    const std::size_t groups = static_cast<std::size_t>(tap_count * ch_tiles);
                    const Spatial::WindowSpan s_copy = span;
                    const Spatial::TapSpan t_copy = taps;

                    return q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        sycl::local_accessor<W, 1> tile(sycl::range<1>(K_WG_SIZE), h);

                        h.parallel_for(
                            sycl::nd_range<1>(sycl::range<1>(groups * K_WG_SIZE),
                                              sycl::range<1>(K_WG_SIZE)),
                            [=](sycl::nd_item<1> it)
                        {
                            const int64_t gid = static_cast<int64_t>(it.get_group(0));
                            const int64_t tap_idx = gid / ch_tiles;
                            const int64_t ch_tile = gid % ch_tiles;
                            const int64_t r = tap_idx / kernel_w;
                            const int64_t s = tap_idx % kernel_w;

                            const int64_t lid = static_cast<int64_t>(it.get_local_id(0));
                            const int64_t sp_lane = lid / K_CH_TILE;
                            const int64_t ch_lane = lid % K_CH_TILE;
                            const int64_t c = ch_tile * K_CH_TILE + ch_lane;
                            const bool valid_c = (c < s_copy.channels);

                            const int64_t row_origin = Indexing::window_origin(
                                r, s_copy.geometry.dilation_h, s_copy.geometry.pad_top);
                            const int64_t col_origin = Indexing::window_origin(
                                s, s_copy.geometry.dilation_w, s_copy.geometry.pad_left);
                            const Detail::ValidTapAxis h_range = Detail::valid_tap_axis(
                                row_origin, s_copy.geometry.stride_h, s_copy.in_h, s_copy.out_h);
                            const Detail::ValidTapAxis w_range = Detail::valid_tap_axis(
                                col_origin, s_copy.geometry.stride_w, s_copy.in_w, s_copy.out_w);

                            const int64_t valid_h = h_range.end - h_range.begin;
                            const int64_t valid_w = w_range.end - w_range.begin;
                            const int64_t total_rows = s_copy.batch * valid_h;

                            Reduce::CompensatedSum<W> acc0;
                            Reduce::CompensatedSum<W> acc1;
                            if (valid_c && valid_h > 0 && valid_w > 0)
                            {
                                const int64_t dy_col_step = out_s.col;
                                const int64_t in_col_step =
                                    s_copy.geometry.stride_w * in_s.col;

                                for (int64_t row_idx = sp_lane; row_idx < total_rows;
                                     row_idx += K_SP_LANES)
                                {
                                    const int64_t n = row_idx / valid_h;
                                    const int64_t h_o = h_range.begin + (row_idx - n * valid_h);
                                    const int64_t h_in = Indexing::origin_coord(
                                        h_o, s_copy.geometry.stride_h, row_origin);
                                    const int64_t w_in0 = Indexing::origin_coord(
                                        w_range.begin, s_copy.geometry.stride_w, col_origin);

                                    const T* dy_ptr =
                                        dy + out_s.offset(n, h_o, w_range.begin, c);
                                    const T* in_ptr = in + in_s.offset(n, h_in, w_in0, c);

                                    int64_t wi = 0;
                                    for (; wi + 1 < valid_w; wi += 2)
                                    {
                                        acc0.accumulate(W(dy_ptr[0]) * W(in_ptr[0]));
                                        acc1.accumulate(
                                            W(dy_ptr[dy_col_step]) * W(in_ptr[in_col_step]));
                                        dy_ptr += 2 * dy_col_step;
                                        in_ptr += 2 * in_col_step;
                                    }
                                    if (wi < valid_w)
                                        acc0.accumulate(W(dy_ptr[0]) * W(in_ptr[0]));
                                }
                            }

                            tile[static_cast<std::size_t>(lid)] =
                                Reduce::CompensatedSum<W>::combine(acc0.value(), acc1.value());
                            sycl::group_barrier(it.get_group());

                            for (int64_t offset = K_SP_LANES / 2; offset > 0; offset >>= 1)
                            {
                                if (sp_lane < offset)
                                {
                                    const std::size_t dst_slot =
                                        static_cast<std::size_t>(sp_lane * K_CH_TILE + ch_lane);
                                    const std::size_t src_slot = static_cast<std::size_t>(
                                        (sp_lane + offset) * K_CH_TILE + ch_lane);
                                    tile[dst_slot] = Reduce::CompensatedSum<W>::combine(
                                        tile[dst_slot], tile[src_slot]);
                                }
                                sycl::group_barrier(it.get_group());
                            }

                            if (sp_lane == 0 && valid_c)
                            {
                                const Indexing::TapCoord tap{r, s, c};
                                dweights[Indexing::tap_offset(t_copy, tap)] =
                                    static_cast<T>(tile[static_cast<std::size_t>(ch_lane)]);
                            }
                        });
                    });
                }

                return Reduce::reduce_segments<Reduce::CompensatedSum, W>(
                    q, static_cast<std::size_t>(segments),
                    static_cast<std::size_t>(span.windows()), geometry,
                    Detail::TapGradientOpen<T, W>(span, dy, in),
                    Detail::TapGradientStore<T, W>(span, taps, dweights), deps);
            }
        }
    }
}
