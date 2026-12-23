/**************************************************************************/
/* band_sweep_plan.hpp                                                    */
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
 * @file band_sweep_plan.hpp
 * @brief Declares plan_band_sweep, which decides whether a banded solve runs as one band sweep.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the fewest rows of a band sweep window. */
            inline constexpr int64_t K_BAND_SWEEP_BASE_ROWS = 32;

            /** @brief Holds the widest sub-group whose chunks a band sweep window splits into. */
            inline constexpr std::size_t K_BAND_SWEEP_WIDEST_SUB_GROUP = 64;

            /**
             * @brief Holds how a band sweep walks a banded triangular solve: windows of rows,
             *        one group per right-hand-side vector of each batch entry.
             * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
             */
            struct BandSweepPlan
            {
                int64_t rows = 0;            /**< Rows of a window; 0 when the sweep cannot run. */
                int64_t streams = 0;         /**< Groups of the launch, one per vector. */
                std::size_t local_bytes = 0; /**< Local memory of one group. */

                /** @brief Returns whether the plan runs a sweep. */
                [[nodiscard]] bool runs() const noexcept
                {
                    return rows > 0;
                }

                /**
                 * @brief Returns whether the plan runs and a row that reaches @p reach steps back
                 *        reads no value older than the window before its own.
                 */
                [[nodiscard]] bool reads_one_window_back(int64_t reach) const noexcept
                {
                    return runs() && reach <= rows;
                }

                /** @brief Returns the work-items of one group: one per row of a window. */
                [[nodiscard]] std::size_t items() const noexcept
                {
                    return static_cast<std::size_t>(rows);
                }

                /** @brief Returns the work-items of the launch. */
                [[nodiscard]] std::size_t launch_items() const noexcept
                {
                    return static_cast<std::size_t>(rows * streams);
                }
            };

            /**
             * @brief Returns the local memory of a window of @p rows rows: its terms and the
             *        solved values one sub-group chunk hands the next.
             * @param wide_bytes Bytes of the running value, Accumulator<T>.
             */
            [[nodiscard]] inline constexpr std::size_t band_sweep_local_bytes(
                int64_t rows, std::size_t wide_bytes) noexcept
            {
                return static_cast<std::size_t>(rows * (rows + 1) + rows) * wide_bytes;
            }

            /**
             * @brief Returns how the device of @p profile sweeps a band of @p order steps whose
             *        rows reach @p reach steps back; a plan that does not run on a CPU, for a
             *        whole triangle, or where the group or its local memory does not fit.
             * @param streams Right-hand-side vectors of every batch entry together.
             * @param wide_bytes Bytes of the running value, Accumulator<T>.
             */
            [[nodiscard]] inline BandSweepPlan plan_band_sweep(const Device::Profile& profile,
                                                               int64_t order, int64_t reach,
                                                               int64_t streams,
                                                               std::size_t wide_bytes)
            {
                if (profile.is_cpu || order <= 0 || reach < 0 || reach >= order ||
                    streams <= 0 || profile.sub_group_size > K_BAND_SWEEP_WIDEST_SUB_GROUP)
                    return BandSweepPlan{};
                // Every sub-group width the device runs divides the rows, all powers of two.
                const int64_t rows = std::max(K_BAND_SWEEP_BASE_ROWS,
                                              static_cast<int64_t>(profile.sub_group_size));
                const std::size_t local_bytes = band_sweep_local_bytes(rows, wide_bytes);
                if (rows > static_cast<int64_t>(profile.max_work_group_size) ||
                    local_bytes > profile.local_mem_bytes)
                    return BandSweepPlan{};
                return BandSweepPlan{rows, streams, local_bytes};
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
