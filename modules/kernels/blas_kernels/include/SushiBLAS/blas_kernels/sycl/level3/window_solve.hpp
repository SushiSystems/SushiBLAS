/**************************************************************************/
/* window_solve.hpp                                                       */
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
 * @file window_solve.hpp
 * @brief Declares solve_window, which solves a window of rows on one work-group, an item a row.
 * @author Mustafa Garip
 * @see modules/kernels/blas_kernels/README.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/chunk_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/chunk_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Solves a window one sub-group chunk after another, returns the item's value
             *        and leaves it at @p solved + its row; a barrier precedes any read of it.
             * @param row The item's terms of the window's steps, none from its own row on.
             * @param rows Rows of the window with an unknown; an item past them holds no step.
             * @pre At most K_CHUNK_WIDEST rows, and every item of the group calls it.
             */
            template<typename Wide, typename Divisor, typename Update>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide solve_window(
                sycl::nd_item<1> item, const StagedRow<Wide>& row, std::int32_t solved,
                std::int32_t rows, const Divisor& divisor, const Update& update, Wide sum)
            {
                const sycl::sub_group lanes = item.get_sub_group();
                const auto r = static_cast<std::int32_t>(item.get_local_id(0));
                const auto width = static_cast<std::int32_t>(lanes.get_local_linear_range());
                const std::int32_t mine = r / width;
                for (std::int32_t k = 0; k * width < rows; ++k)
                {
                    const std::int32_t first = k * width;
                    if (k > 0)
                        sycl::group_barrier(item.get_group());
                    if (mine >= k && k > 0)
                        sum = subtract_chunk(row.chunk(first - width, width),
                                             solved + first - width, width, update, sum);
                    if (mine == k)
                    {
                        sum = ChunkSolve(lanes, row.chunk(first, width), divisor, update)
                                  .solved(sum);
                        row.local[solved + r] = sum;
                    }
                }
                return sum;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
