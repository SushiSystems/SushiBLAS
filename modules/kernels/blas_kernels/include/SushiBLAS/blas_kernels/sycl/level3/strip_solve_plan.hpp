/**************************************************************************/
/* strip_solve_plan.hpp                                                   */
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
 * @file strip_solve_plan.hpp
 * @brief Declares solves_block_by_strips, which picks the strip solve for a diagonal block.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/solve_local_memory.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the rows of one strip, which one work-item holds for its vectors. */
            inline constexpr int64_t K_STRIP_ROWS = 4;

            /** @brief Holds the right-hand-side vectors one work-item of a strip solve holds. */
            inline constexpr int64_t K_STRIP_ITEM_VECTORS = 2;

            /** @brief Holds the right-hand-side vectors one work-group of a strip solve takes. */
            inline constexpr int64_t K_STRIP_GROUP_VECTORS = 32;

            /** @brief Holds the work-items that share one strip, one per pair of vectors. */
            inline constexpr int64_t K_STRIP_ITEMS_PER_STRIP =
                K_STRIP_GROUP_VECTORS / K_STRIP_ITEM_VECTORS;

            /** @brief Holds the widest diagonal block a strip solve takes. */
            inline constexpr int64_t K_STRIP_WIDEST_BLOCK = 128;

            /** @brief Returns the strips of a block of @p width steps, the last one partial. */
            [[nodiscard]] constexpr int64_t strip_count(int64_t width) noexcept
            {
                return (width + K_STRIP_ROWS - 1) / K_STRIP_ROWS;
            }

            /** @brief Returns the work-items of one strip solve group for a block of @p width. */
            [[nodiscard]] constexpr std::size_t strip_solve_items(int64_t width) noexcept
            {
                return static_cast<std::size_t>(strip_count(width) * K_STRIP_ITEMS_PER_STRIP);
            }

            /**
             * @brief Returns the local memory of a strip solve: the block's lower triangle and
             *        diagonal packed by row, and two strips of solved values.
             */
            [[nodiscard]] constexpr std::size_t strip_solve_local_bytes(
                int64_t width, std::size_t wide_bytes, std::size_t element_bytes) noexcept
            {
                const std::size_t steps = static_cast<std::size_t>(width > 0 ? width : 0);
                return local_array_bytes(steps * (steps + 1) / 2, element_bytes) +
                       local_array_bytes(static_cast<std::size_t>(2 * K_STRIP_ROWS *
                                                                  K_STRIP_GROUP_VECTORS),
                                         wide_bytes);
            }

            /**
             * @brief Tells whether a diagonal block of a whole triangle is solved in strips:
             *        off a CPU, for a block of 2 to K_STRIP_WIDEST_BLOCK steps whose group and
             *        local memory fit the device.
             * @param wide_bytes Bytes of one running value, Accumulator<T>.
             */
            [[nodiscard]] inline bool solves_block_by_strips(const Device::Profile& p,
                                                             int64_t width,
                                                             std::size_t wide_bytes,
                                                             std::size_t element_bytes) noexcept
            {
                if (p.is_cpu || width < 2 || width > K_STRIP_WIDEST_BLOCK)
                    return false;
                return strip_solve_items(width) <= p.max_work_group_size &&
                       strip_solve_local_bytes(width, wide_bytes, element_bytes) <=
                           solve_local_budget(p);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
