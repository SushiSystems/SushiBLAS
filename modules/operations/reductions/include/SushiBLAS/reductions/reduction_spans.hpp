/**************************************************************************/
/* reduction_spans.hpp                                                    */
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
 * @file reduction_spans.hpp
 * @brief Declares axis_span_for and spatial_span_for, the span builders the segmented reductions share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/reduction/reduce_axis.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Resolves a rank-2 tensor and an axis into the stride pair a segmented reduction walks.
         * @param axis 0 reduces down the columns, 1 along the rows.
         * @param result Rank-1 tensor with one element per surviving position.
         * @throws std::invalid_argument on a rank, axis or length mismatch.
         * @see modules/operations/MATH_README.md
         */
        [[nodiscard]] inline Reduce::AxisSpan axis_span_for(const Tensor& t, int axis,
                                                            const Tensor& result,
                                                            const char* name)
        {
            require_rank(t, 2, name, "t");
            require_operand(axis == 0 || axis == 1, name, "axis",
                            "is {}; a rank-2 operand has axes 0 and 1", axis);
            require_rank(result, 1, name, "result");

            // The surviving axis is the one not folded away; its extent is the number of folds; see modules/operations/MATH_README.md.
            const int kept = 1 - axis;

            require_extent(result.num_elements, t.shape[kept], "elements", name, "result");

            Reduce::AxisSpan span;
            span.segments       = static_cast<std::size_t>(t.shape[kept]);
            span.extent         = static_cast<std::size_t>(t.shape[axis]);
            span.segment_stride = static_cast<std::size_t>(t.strides[kept]);
            span.element_stride = static_cast<std::size_t>(t.strides[axis]);
            span.out_stride     = static_cast<std::size_t>(result.strides[0]);
            return span;
        }

        /**
         * @brief Resolves an NHWC tensor into the geometry that folds H and W away: `[N, H, W, C] -> [N, C]`.
         * @param t Must be rank 4, NHWC, with rows contiguous with one another.
         * @param result Rank-2 `[N, C]` tensor with one element per surviving pair.
         * @throws std::invalid_argument on a rank or shape mismatch, or a row-sliced view.
         * @see modules/operations/MATH_README.md
         */
        [[nodiscard]] inline Reduce::AxisSpan spatial_span_for(const Tensor& t, const Tensor& result,
                                                               const char* name)
        {
            require_rank(t, 4, name, "t");
            require_rank(result, 2, name, "result");
            require_extent(result.shape[0], t.shape[0], "rows", name, "result");
            require_extent(result.shape[1], t.shape[3], "columns", name, "result");
            require_operand(t.strides[1] == t.strides[2] * t.shape[2], name, "t",
                            "is a row-sliced view: row stride {}, column stride {}, width {}; "
                            "materialise it first",
                            t.strides[1], t.strides[2], t.shape[2]);

            Reduce::AxisSpan span;
            span.segments  = static_cast<std::size_t>(t.shape[3]);              // c
            span.segments2 = static_cast<std::size_t>(t.shape[0]);              // n
            span.extent    = static_cast<std::size_t>(t.shape[1] * t.shape[2]); // h * w
            span.segment_stride  = static_cast<std::size_t>(t.strides[3]);
            span.segment_stride2 = static_cast<std::size_t>(t.strides[0]);
            span.element_stride  = static_cast<std::size_t>(t.strides[2]);
            span.out_stride      = static_cast<std::size_t>(result.strides[1]);
            return span;
        }
    } // namespace Dispatch
} // namespace SushiBLAS
