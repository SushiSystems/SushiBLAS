/**************************************************************************/
/* window_parts.hpp                                                       */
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
 * @file window_parts.hpp
 * @brief Declares the kinds of window operation that split along batch entries: their shapes, maps and launches.
 * @author Mustafa Garip
 * @see modules/operations/spatial/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial_kernels/window_split.hpp>
#include <SushiBLAS/spatial_kernels/sycl/col2im.hpp>
#include <SushiBLAS/spatial_kernels/sycl/pool_avg.hpp>
#include <SushiBLAS/spatial_kernels/sycl/pool_max.hpp>
#include <SushiBLAS/spatial_kernels/sycl/upsample.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_dot.hpp>

#include "window_part.hpp"

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /** @brief Returns the home cells of one batch entry times the taps of one window. */
            [[nodiscard]] constexpr std::uint64_t entry_taps(int64_t height, int64_t width,
                                                             const Spatial::WindowSpan& span) noexcept
            {
                return static_cast<std::uint64_t>(height * width * span.channels * span.geometry.kernel_h *
                                                  span.geometry.kernel_w);
            }
        } // namespace Detail

        /**
         * @brief Is the shape of window_dot and its input gradient beyond the span: the strides of the taps.
         * @see modules/operations/spatial/README.md
         */
        struct TapWindowShape
        {
            static constexpr std::size_t K_FIELDS = 3; /**< Row, column and channel strides. */

            Spatial::TapSpan taps; /**< How the `[kernel_h, kernel_w, C]` taps are addressed. */

            /** @brief Returns the three strides. */
            [[nodiscard]] std::array<int64_t, K_FIELDS> fields() const noexcept
            {
                return {taps.row_stride, taps.col_stride, taps.channel_stride};
            }

            /** @brief Returns the shape fields() gave. */
            [[nodiscard]] static TapWindowShape from(const std::array<int64_t, K_FIELDS>& f) noexcept
            {
                return TapWindowShape{Spatial::TapSpan{f[0], f[1], f[2]}};
            }

            /** @brief Returns where the taps lie; every part reads them whole. */
            [[nodiscard]] Kernels::WholePlace place(const Spatial::WindowSpan& span, const OperandBinding& binding,
                                                    std::uint64_t element_bytes) const noexcept
            {
                const int64_t elements = (span.geometry.kernel_h - 1) * taps.row_stride +
                                         (span.geometry.kernel_w - 1) * taps.col_stride +
                                         (span.channels - 1) * taps.channel_stride + 1;
                return Kernels::WholePlace{static_cast<std::uint32_t>(binding.slot),
                                           static_cast<std::uint64_t>(binding.byte_offset), element_bytes, elements};
            }
        };

        /**
         * @brief Is the shape of col2im beyond the span: the strides of the column matrix.
         * @see modules/operations/spatial/README.md
         */
        struct ColumnWindowShape
        {
            static constexpr std::size_t K_FIELDS = 2; /**< Row and element strides. */

            Spatial::ColumnSpan columns; /**< How the column matrix is addressed. */

            /** @brief Returns the two strides. */
            [[nodiscard]] std::array<int64_t, K_FIELDS> fields() const noexcept
            {
                return {columns.row_stride, columns.element_stride};
            }

            /** @brief Returns the shape fields() gave. */
            [[nodiscard]] static ColumnWindowShape from(const std::array<int64_t, K_FIELDS>& f) noexcept
            {
                return ColumnWindowShape{Spatial::ColumnSpan{f[0], f[1]}};
            }
        };

        /**
         * @brief Is the shape of nearest upsampling's gradient beyond the span: its two scales.
         * @see modules/operations/spatial/README.md
         */
        struct ScaleWindowShape
        {
            static constexpr std::size_t K_FIELDS = 2; /**< The vertical and horizontal scales. */

            int64_t scale_h = 1; /**< The vertical repeat count. */
            int64_t scale_w = 1; /**< The horizontal repeat count. */

            /** @brief Returns the two scales. */
            [[nodiscard]] std::array<int64_t, K_FIELDS> fields() const noexcept
            {
                return {scale_h, scale_w};
            }

            /** @brief Returns the shape fields() gave. */
            [[nodiscard]] static ScaleWindowShape from(const std::array<int64_t, K_FIELDS>& f) noexcept
            {
                return ScaleWindowShape{f[0], f[1]};
            }
        };

        /**
         * @brief Is max pooling: operands in, out, indices.
         * @see modules/operations/spatial/README.md
         */
        struct PoolMaxWindow
        {
            using Shape = NoWindowShape;                 /**< Nothing beyond the span. */
            static constexpr std::size_t K_OPERANDS = 3; /**< in, out, indices. */

            /** @brief Returns in read and out and indices written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape&,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                return Kernels::WindowSplitShape{span.batch, {input_entries(span, b[0], element_bytes)}, {},
                                                 {output_entries(span, b[1], element_bytes),
                                                  output_entries(span, b[2], sizeof(int64_t))},
                                                 Detail::entry_taps(span.out_h, span.out_w, span)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape&,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::pool_max<T>(q, span, operand_address<const T>(table, b[0]),
                                                  operand_address<T>(table, b[1]),
                                                  operand_address<int64_t>(table, b[2]), entries, deps);
            }
        };

        /**
         * @brief Is the gradient of max pooling: operands dy, indices, dx.
         * @see modules/operations/spatial/README.md
         */
        struct PoolMaxBackwardWindow
        {
            using Shape = NoWindowShape;                 /**< Nothing beyond the span. */
            static constexpr std::size_t K_OPERANDS = 3; /**< dy, indices, dx. */

            /** @brief Returns dy and indices read and dx written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape&,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                return Kernels::WindowSplitShape{span.batch,
                                                 {output_entries(span, b[0], element_bytes),
                                                  output_entries(span, b[1], sizeof(int64_t))},
                                                 {}, {input_entries(span, b[2], element_bytes)},
                                                 Detail::entry_taps(span.in_h, span.in_w, span)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape&,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::pool_max_backward<T>(q, span, operand_address<const T>(table, b[0]),
                                                           operand_address<const int64_t>(table, b[1]),
                                                           operand_address<T>(table, b[2]), entries, deps);
            }
        };

        /**
         * @brief Is average pooling: operands in, out.
         * @see modules/operations/spatial/README.md
         */
        struct PoolAvgWindow
        {
            using Shape = NoWindowShape;                 /**< Nothing beyond the span. */
            static constexpr std::size_t K_OPERANDS = 2; /**< in, out. */

            /** @brief Returns in read and out written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape&,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                return Kernels::WindowSplitShape{span.batch, {input_entries(span, b[0], element_bytes)}, {},
                                                 {output_entries(span, b[1], element_bytes)},
                                                 Detail::entry_taps(span.out_h, span.out_w, span)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape&,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::pool_avg<T>(q, span, operand_address<const T>(table, b[0]),
                                                  operand_address<T>(table, b[1]), entries, deps);
            }
        };

        /**
         * @brief Is the gradient of average pooling: operands dy, dx.
         * @see modules/operations/spatial/README.md
         */
        struct PoolAvgBackwardWindow
        {
            using Shape = NoWindowShape;                 /**< Nothing beyond the span. */
            static constexpr std::size_t K_OPERANDS = 2; /**< dy, dx. */

            /** @brief Returns dy read and dx written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape&,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                return Kernels::WindowSplitShape{span.batch, {output_entries(span, b[0], element_bytes)}, {},
                                                 {input_entries(span, b[1], element_bytes)},
                                                 Detail::entry_taps(span.in_h, span.in_w, span)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape&,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::pool_avg_backward<T>(q, span, operand_address<const T>(table, b[0]),
                                                           operand_address<T>(table, b[1]), entries, deps);
            }
        };

        /**
         * @brief Is the per-channel weighted window sum: operands in, weights, out.
         * @see modules/operations/spatial/README.md
         */
        struct WindowDotWindow
        {
            using Shape = TapWindowShape;                /**< The strides of the taps. */
            static constexpr std::size_t K_OPERANDS = 3; /**< in, weights, out. */

            /** @brief Returns in read by batch entry, the taps read whole and out written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape& shape,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                return Kernels::WindowSplitShape{span.batch, {input_entries(span, b[0], element_bytes)},
                                                 {shape.place(span, b[1], element_bytes)},
                                                 {output_entries(span, b[2], element_bytes)},
                                                 2 * Detail::entry_taps(span.out_h, span.out_w, span)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape& shape,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::window_dot<T>(q, span, shape.taps, operand_address<const T>(table, b[0]),
                                                    operand_address<const T>(table, b[1]),
                                                    operand_address<T>(table, b[2]), entries, deps);
            }
        };

        /**
         * @brief Is the input gradient of the weighted window sum: operands dy, weights, dx.
         * @see modules/operations/spatial/README.md
         */
        struct WindowDotBackwardWindow
        {
            using Shape = TapWindowShape;                /**< The strides of the taps. */
            static constexpr std::size_t K_OPERANDS = 3; /**< dy, weights, dx. */

            /** @brief Returns dy read by batch entry, the taps read whole and dx written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape& shape,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                return Kernels::WindowSplitShape{span.batch, {output_entries(span, b[0], element_bytes)},
                                                 {shape.place(span, b[1], element_bytes)},
                                                 {input_entries(span, b[2], element_bytes)},
                                                 2 * Detail::entry_taps(span.in_h, span.in_w, span)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape& shape,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::window_dot_backward<T>(q, span, shape.taps,
                                                             operand_address<const T>(table, b[0]),
                                                             operand_address<const T>(table, b[1]),
                                                             operand_address<T>(table, b[2]), entries, deps);
            }
        };

        /**
         * @brief Is col2im: operands cols, image; one entry's rows of cols are its out_h * out_w windows.
         * @see modules/operations/spatial/README.md
         */
        struct Col2imWindow
        {
            using Shape = ColumnWindowShape;             /**< The strides of the column matrix. */
            static constexpr std::size_t K_OPERANDS = 2; /**< cols, image. */

            /** @brief Returns the rows of cols read and the image written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape& shape,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                const int64_t rows = span.out_h * span.out_w;
                const int64_t patch = span.patch_elements();
                const int64_t elements = rows <= 0 || patch <= 0
                                             ? 0
                                             : (rows - 1) * shape.columns.row_stride +
                                                   (patch - 1) * shape.columns.element_stride + 1;
                const Kernels::BatchPlace cols{static_cast<std::uint32_t>(b[0].slot),
                                               static_cast<std::uint64_t>(b[0].byte_offset), element_bytes,
                                               rows * shape.columns.row_stride, elements};
                return Kernels::WindowSplitShape{span.batch, {cols}, {}, {input_entries(span, b[1], element_bytes)},
                                                 Detail::entry_taps(span.in_h, span.in_w, span)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape& shape,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::col2im<T>(q, span, shape.columns, operand_address<const T>(table, b[0]),
                                                operand_address<T>(table, b[1]), entries, deps);
            }
        };

        /**
         * @brief Is the gradient of nearest upsampling: operands dy, dx.
         * @see modules/operations/spatial/README.md
         */
        struct UpsampleNearestBackwardWindow
        {
            using Shape = ScaleWindowShape;              /**< The two scales. */
            static constexpr std::size_t K_OPERANDS = 2; /**< dy, dx. */

            /** @brief Returns dy read and dx written by batch entry. */
            [[nodiscard]] static Kernels::WindowSplitShape split_shape(const Spatial::WindowSpan& span, const Shape& shape,
                                                                       const std::array<OperandBinding, K_OPERANDS>& b,
                                                                       std::uint64_t element_bytes)
            {
                return Kernels::WindowSplitShape{span.batch, {output_entries(span, b[0], element_bytes)}, {},
                                                 {input_entries(span, b[1], element_bytes)},
                                                 static_cast<std::uint64_t>(span.in_h * span.in_w * span.channels *
                                                                            shape.scale_h * shape.scale_w)};
            }

            /** @brief Submits the entries after deps. */
            template<typename T>
            static sycl::event run(sycl::queue& q, const Spatial::WindowSpan& span, const Shape& shape,
                                   const std::array<OperandBinding, K_OPERANDS>& b,
                                   const SushiRuntime::BoundOperands& table, Kernels::BatchRange entries,
                                   const std::vector<sycl::event>& deps)
            {
                return Kernels::SYCL::upsample_nearest_backward<T>(q, span, shape.scale_h, shape.scale_w,
                                                                   operand_address<const T>(table, b[0]),
                                                                   operand_address<T>(table, b[1]), entries, deps);
            }
        };
    } // namespace Dispatch
} // namespace SushiBLAS
