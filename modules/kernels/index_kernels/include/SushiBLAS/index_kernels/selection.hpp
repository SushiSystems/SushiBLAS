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
 * @brief Declares the rules the top-k mask and the row selection share on host and device.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns whether a, at position ia, ranks before b, at position ib, in a row.
         * @see modules/kernels/index_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] inline bool outranks(T a, int64_t ia, T b, int64_t ib) noexcept
        {
            // A NaN ranks above every number; equal values rank by position.
            const bool a_is_nan = !(a == a);
            const bool b_is_nan = !(b == b);
            if (a_is_nan || b_is_nan)
                return a_is_nan && (!b_is_nan || ia < ib);
            if (a > b)
                return true;
            if (b > a)
                return false;
            return ia < ib;
        }

        /**
         * @brief Returns whether element c of a row is among the k that rank first.
         * @param stride Elements between two consecutive elements of the row.
         * @see modules/kernels/index_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] inline bool is_in_top_k(const T* row, int64_t stride, int64_t cols,
                                              int64_t c, int64_t k) noexcept
        {
            const T value = row[c * stride];
            int64_t ahead = 0;
            for (int64_t j = 0; j < cols && ahead < k; ++j)
            {
                if (j != c && outranks(row[j * stride], j, value, c))
                    ++ahead;
            }
            return ahead < k;
        }

        /**
         * @brief Writes the positions of the nonzero elements of mask, ascending, into index.
         * @param capacity The slots of index; a slot past the selection holds rows.
         * @param count Receives the number of slots that hold a selected row.
         * @see modules/kernels/index_kernels/README.md
         */
        template<typename T>
        inline void select_rows_in_order(const T* mask, int64_t rows, int64_t mask_stride,
                                         int32_t* index, int64_t capacity, int64_t index_stride,
                                         int32_t* count) noexcept
        {
            int64_t filled = 0;
            for (int64_t r = 0; r < rows && filled < capacity; ++r)
            {
                if (!(mask[r * mask_stride] == T(0)))
                {
                    index[filled * index_stride] = static_cast<int32_t>(r);
                    ++filled;
                }
            }
            *count = static_cast<int32_t>(filled);
            for (int64_t i = filled; i < capacity; ++i)
                index[i * index_stride] = static_cast<int32_t>(rows);
        }
    } // namespace Kernels
} // namespace SushiBLAS
