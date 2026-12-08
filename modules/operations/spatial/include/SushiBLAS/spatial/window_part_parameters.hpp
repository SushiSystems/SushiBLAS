/**************************************************************************/
/* window_part_parameters.hpp                                             */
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
 * @file window_part_parameters.hpp
 * @brief Declares WindowArgs and window_args, what a part of a window operation carries in a split's parameters.
 * @author Mustafa Garip
 * @see modules/operations/spatial/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /// @brief Fields of a WindowSpan a part carries: six extents, eight strides, eight geometry fields.
        inline constexpr std::size_t K_WINDOW_SPAN_FIELDS = 22;

        /// @brief Bits of each extent, stride and geometry field a window part carries.
        inline constexpr unsigned K_WINDOW_PART_FIELD_BITS = 32;

        /**
         * @brief Holds what one part of a window operation reads beside its operands: the span's
         *        fields and the kind's own fields, each in K_WINDOW_PART_FIELD_BITS bits.
         * @tparam K Fields of the kind's shape.
         * @see modules/operations/spatial/README.md
         */
        template<std::size_t K>
        struct WindowArgs
        {
            std::array<std::uint32_t, K_WINDOW_SPAN_FIELDS> span; /**< The span, in window_span_fields order. */
            std::array<std::uint32_t, K> shape;                   /**< The kind's own fields. */
        };

        /**
         * @brief Is the shape of a kind that reads nothing beyond the span.
         * @see modules/operations/spatial/README.md
         */
        struct NoWindowShape
        {
            static constexpr std::size_t K_FIELDS = 0; /**< No field. */

            /** @brief Returns no field. */
            [[nodiscard]] std::array<int64_t, K_FIELDS> fields() const noexcept
            {
                return {};
            }

            /** @brief Returns the shape fields() gave. */
            [[nodiscard]] static NoWindowShape from([[maybe_unused]] const std::array<int64_t, K_FIELDS>& fields) noexcept
            {
                return NoWindowShape{};
            }
        };

        namespace Detail
        {
            /** @brief Returns the fields of span in the order a part carries them. */
            [[nodiscard]] inline std::array<int64_t, K_WINDOW_SPAN_FIELDS> window_span_fields(const Spatial::WindowSpan& span) noexcept
            {
                const Spatial::ConvGeometry& g = span.geometry;
                return {span.batch, span.in_h, span.in_w, span.channels, span.out_h, span.out_w,
                        span.in_batch_stride, span.in_row_stride, span.in_col_stride, span.in_channel_stride,
                        span.out_batch_stride, span.out_row_stride, span.out_col_stride, span.out_channel_stride,
                        g.kernel_h, g.kernel_w, g.stride_h, g.stride_w, g.dilation_h, g.dilation_w,
                        g.pad_top, g.pad_left};
            }

            /** @brief Returns the span window_span_fields gave. */
            [[nodiscard]] inline Spatial::WindowSpan window_span_from(const std::array<std::uint32_t, K_WINDOW_SPAN_FIELDS>& f) noexcept
            {
                Spatial::WindowSpan span;
                span.batch = f[0];
                span.in_h = f[1];
                span.in_w = f[2];
                span.channels = f[3];
                span.out_h = f[4];
                span.out_w = f[5];
                span.in_batch_stride = f[6];
                span.in_row_stride = f[7];
                span.in_col_stride = f[8];
                span.in_channel_stride = f[9];
                span.out_batch_stride = f[10];
                span.out_row_stride = f[11];
                span.out_col_stride = f[12];
                span.out_channel_stride = f[13];
                Spatial::ConvGeometry& g = span.geometry;
                g.kernel_h = f[14];
                g.kernel_w = f[15];
                g.stride_h = f[16];
                g.stride_w = f[17];
                g.dilation_h = f[18];
                g.dilation_w = f[19];
                g.pad_top = f[20];
                g.pad_left = f[21];
                return span;
            }

            /** @brief Returns fields narrowed to K_WINDOW_PART_FIELD_BITS bits, or nothing when one is below zero or too wide. */
            template<std::size_t N>
            [[nodiscard]] std::optional<std::array<std::uint32_t, N>> narrow_fields(const std::array<int64_t, N>& fields) noexcept
            {
                std::array<std::uint32_t, N> narrow{};
                for (std::size_t i = 0; i < N; ++i)
                {
                    if (fields[i] < 0 || (static_cast<std::uint64_t>(fields[i]) >> K_WINDOW_PART_FIELD_BITS) != 0)
                        return std::nullopt;
                    narrow[i] = static_cast<std::uint32_t>(fields[i]);
                }
                return narrow;
            }

            /** @brief Returns fields widened back to signed counts. */
            template<std::size_t N>
            [[nodiscard]] std::array<int64_t, N> widen_fields(const std::array<std::uint32_t, N>& fields) noexcept
            {
                std::array<int64_t, N> wide{};
                for (std::size_t i = 0; i < N; ++i)
                    wide[i] = fields[i];
                return wide;
            }
        } // namespace Detail

        /**
         * @brief Returns the arguments of a window part, or nothing when a field is below zero or
         *        does not fit K_WINDOW_PART_FIELD_BITS bits.
         * @see modules/operations/spatial/README.md
         */
        template<typename Shape>
        [[nodiscard]] std::optional<WindowArgs<Shape::K_FIELDS>> window_args(const Spatial::WindowSpan& span,
                                                                             const Shape& shape) noexcept
        {
            const auto narrow_span = Detail::narrow_fields(Detail::window_span_fields(span));
            const auto narrow_shape = Detail::narrow_fields(shape.fields());
            if (!narrow_span || !narrow_shape)
                return std::nullopt;
            return WindowArgs<Shape::K_FIELDS>{*narrow_span, *narrow_shape};
        }
    } // namespace Dispatch
} // namespace SushiBLAS
