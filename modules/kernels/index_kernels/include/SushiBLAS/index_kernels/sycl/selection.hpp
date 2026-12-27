/**************************************************************************/
/* selection.hpp                                                          */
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
 * @file selection.hpp
 * @brief Defines the SYCL kernels of the top-k mask and the row selection.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/strided_map.hpp>
#include <SushiBLAS/launch/submit_nothing.hpp>

#include <SushiBLAS/index_kernels/spans.hpp>
#include <SushiBLAS/index_kernels/selection.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Writes 1 where an element is among the k first of its row, one work-item per
             *        element, each reading its whole row.
             * @see modules/kernels/index_kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event top_k_mask(sycl::queue& queue, const MatrixSpan& values_span,
                                                 const T* values, int64_t k,
                                                 const MatrixSpan& mask_span, T* mask,
                                                 const std::vector<sycl::event>& deps)
            {
                const int64_t total = values_span.rows * values_span.cols;
                if (total <= 0)
                    return Launch::Detail::submit_nothing(queue, deps);

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::for_each_coordinate<2>(h, queue, {values_span.rows, values_span.cols},
                                                   [=](const std::array<int64_t, 2>& at)
                    {
                        const int64_t r = at[0];
                        const int64_t c = at[1];
                        const T* row = values + values_span.offset(r, 0);
                        mask[mask_span.offset(r, c)] =
                            is_in_top_k(row, values_span.col_stride, values_span.cols, c, k)
                                ? T(1) : T(0);
                    });
                });
            }

            /**
             * @brief Writes the rows mask selects into index and their number into count, on one
             *        work-item, in the order the reference walks.
             * @see modules/kernels/index_kernels/README.md
             */
            template<typename T>
            [[nodiscard]] sycl::event select_rows(sycl::queue& queue, const T* mask, int64_t rows,
                                                  int64_t mask_stride, int32_t* index,
                                                  int64_t capacity, int64_t index_stride,
                                                  int32_t* count,
                                                  const std::vector<sycl::event>& deps)
            {
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::indexed(h, queue, 1, [=](std::size_t)
                    {
                        select_rows_in_order(mask, rows, mask_stride, index, capacity,
                                             index_stride, count);
                    });
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
