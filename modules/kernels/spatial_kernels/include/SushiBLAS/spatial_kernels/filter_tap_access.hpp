/**************************************************************************/
/* filter_tap_access.hpp                                                  */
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
 * @file filter_tap_access.hpp
 * @brief Declares FilterTapAccess, which reads chosen taps of a filter bank as a matrix.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/launch/fast_divisor.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gathered_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>

#include <SushiBLAS/spatial_kernels/stride_phase.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Names the axis of a matrix that counts the taps and filters of a bank. */
        enum class TapAxis : std::uint8_t
        {
            Rows,   /**< A row is a tap of a filter; a column an input channel. */
            Columns /**< The transpose. */
        };

        /**
         * @brief Reads a filter bank `[filters, kernel_h, kernel_w, channels]` as the matrix whose
         *        line `(u * taps_w + v) * filters + f` holds the channels of filter f under tap
         *        (u, v) of one stride phase.
         * @tparam Axis Which index counts those lines; the other counts input channels.
         * @see modules/kernels/spatial_kernels/README.md
         */
        template<TapAxis Axis>
        struct FilterTapAccess
        {
            /** @brief Names the access of the transpose. */
            using Transposed =
                FilterTapAccess<Axis == TapAxis::Rows ? TapAxis::Columns : TapAxis::Rows>;

            int64_t origin = 0;            /**< Offset of the first tap in a filter. */
            int64_t filter_stride = 0;     /**< Elements between two filters. */
            int64_t row_step = 0;          /**< Elements between two chosen tap rows. */
            int64_t col_step = 0;          /**< Elements between two chosen taps of a row. */
            Launch::FastDivisor32 filters; /**< Filters of the bank. */
            Launch::FastDivisor32 taps_w;  /**< Chosen taps in a tap row. */

            /** @brief Returns the offset of element (r, c); every element is stored. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr int64_t offset(int64_t r,
                                                                          int64_t c) const noexcept
            {
                const int64_t line = Axis == TapAxis::Rows ? r : c;
                const int64_t channel = Axis == TapAxis::Rows ? c : r;
                const Launch::DivMod32 deep = filters.divmod(static_cast<std::uint32_t>(line));
                const Launch::DivMod32 across = taps_w.divmod(deep.quotient);
                return origin + static_cast<int64_t>(deep.remainder) * filter_stride +
                       static_cast<int64_t>(across.quotient) * row_step +
                       static_cast<int64_t>(across.remainder) * col_step + channel;
            }

            /**
             * @brief Returns element (r, c).
             * @pre (r, c) lies inside the matrix.
             */
            template<typename T>
            [[nodiscard]] constexpr T at(const T* p, int64_t r, int64_t c) const noexcept
            {
                return p[offset(r, c)];
            }

            /** @brief Returns the access that reads element (r, c) as this one reads (c, r). */
            [[nodiscard]] constexpr Transposed transposed() const noexcept
            {
                return Transposed{origin, filter_stride, row_step, col_step, filters, taps_w};
            }

            /** @brief Returns whether every @p width channels from a multiple of it on start a
             *         multiple of it into the bank. */
            [[nodiscard]] constexpr bool holds_whole_runs(int64_t width) const noexcept
            {
                return origin % width == 0 && filter_stride % width == 0 &&
                       row_step % width == 0 && col_step % width == 0;
            }
        };

        /**
         * @brief Returns the taps of one stride phase of a dense filter bank.
         * @param filters Filters of the bank.
         * @param span The convolution; its channels are the bank's input channels.
         * @pre The phase holds a tap.
         */
        [[nodiscard]] constexpr FilterTapAccess<TapAxis::Rows> phase_taps(
            const Spatial::WindowSpan& span, const StridePhasePair& phase, int64_t filters)
        {
            const int64_t tap_row = span.geometry.kernel_w * span.channels;
            FilterTapAccess<TapAxis::Rows> access;
            access.origin = phase.h.first_tap * tap_row + phase.w.first_tap * span.channels;
            access.filter_stride = span.patch_elements();
            access.row_step = phase.h.tap_step * tap_row;
            access.col_step = phase.w.tap_step * span.channels;
            access.filters = Launch::FastDivisor32(static_cast<std::uint32_t>(filters));
            access.taps_w = Launch::FastDivisor32(static_cast<std::uint32_t>(phase.w.taps));
            return access;
        }

        /** @brief Describes the taps of a filter bank: read in runs along the input channels. */
        template<TapAxis Axis>
        struct GemmOperandTraits<FilterTapAccess<Axis>>
            : GatheredOperandTraits<FilterTapAccess<Axis>, Axis == TapAxis::Rows
                                                               ? OperandRuns::AlongRows
                                                               : OperandRuns::AlongColumns>
        {

        };
    } // namespace Kernels
} // namespace SushiBLAS
