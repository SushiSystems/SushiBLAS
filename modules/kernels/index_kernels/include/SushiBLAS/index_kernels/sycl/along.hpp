/**************************************************************************/
/* along.hpp                                                              */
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
 * @file along.hpp
 * @brief Defines the SYCL kernels that pick one element per row and write it back.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/strided_map.hpp>
#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/indexed_view.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>

#include <SushiBLAS/index_kernels/spans.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Copies `picked[r] = values[r, index[r]]`, one work-item per row.
             * @see modules/kernels/index_kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event take_along(sycl::queue& queue, const MatrixSpan& values_span,
                                                 const T* values, const Index* index,
                                                 int64_t index_stride, T* picked,
                                                 int64_t picked_stride,
                                                 const std::vector<sycl::event>& deps)
            {
                if (values_span.rows <= 0)
                    return Launch::Detail::submit_nothing(queue, deps);

                const auto out = Launch::strided_view<T, 1>(picked, {values_span.rows},
                                                            {picked_stride});
                const Launch::IndexedView<T, Index, 1> selected{
                    values,
                    Launch::ElementView<2>{{values_span.rows, values_span.cols},
                                           {values_span.row_stride, values_span.col_stride}},
                    index, index_stride};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::strided_map(h, queue, out, [](T value) { return value; }, selected);
                });
            }

            /**
             * @brief Writes `(c == index[r]) ? picked[r] : 0`, one work-item per element.
             * @see modules/kernels/index_kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event put_along(sycl::queue& queue, const T* picked,
                                                int64_t picked_stride, const Index* index,
                                                int64_t index_stride,
                                                const MatrixSpan& values_span, T* values,
                                                const std::vector<sycl::event>& deps)
            {
                const int64_t total = values_span.rows * values_span.cols;
                if (total <= 0)
                    return Launch::Detail::submit_nothing(queue, deps);

                const std::array<int64_t, 2> extents{values_span.rows, values_span.cols};
                const auto out = Launch::strided_view<T, 2>(
                    values, extents, {values_span.row_stride, values_span.col_stride});
                const auto spread = Launch::strided_view<const T, 2>(
                    picked, extents, {picked_stride, int64_t{0}});
                const Launch::IndexMatchView<Index, 1> hit{index, index_stride};

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::strided_map(h, queue, out,
                                        [](T value, bool selected) { return selected ? value : T(0); },
                                        spread, hit);
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
