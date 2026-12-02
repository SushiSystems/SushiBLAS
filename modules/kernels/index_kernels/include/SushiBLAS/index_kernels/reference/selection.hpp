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
 * @brief Defines the reference kernels of the top-k mask and the row selection.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/index_kernels/spans.hpp>
#include <SushiBLAS/index_kernels/selection.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Reference
        {
            /**
             * @brief Writes 1 where an element of values is among the k first of its row, else 0.
             * @pre mask overlaps not values.
             * @see modules/kernels/index_kernels/README.md
             */
            template<typename T>
            void top_k_mask(const MatrixSpan& values_span, const T* values, int64_t k,
                            const MatrixSpan& mask_span, T* mask)
            {
                for (int64_t r = 0; r < values_span.rows; ++r)
                {
                    const T* row = values + values_span.offset(r, 0);
                    for (int64_t c = 0; c < values_span.cols; ++c)
                        mask[mask_span.offset(r, c)] =
                            is_in_top_k(row, values_span.col_stride, values_span.cols, c, k)
                                ? T(1) : T(0);
                }
            }

            /**
             * @brief Writes the rows mask selects into index and their number into count.
             * @see modules/kernels/index_kernels/README.md
             */
            template<typename T>
            void select_rows(const T* mask, int64_t rows, int64_t mask_stride, int32_t* index,
                             int64_t capacity, int64_t index_stride, int32_t* count)
            {
                select_rows_in_order(mask, rows, mask_stride, index, capacity, index_stride,
                                     count);
            }
        } // namespace Reference
    } // namespace Kernels
} // namespace SushiBLAS
