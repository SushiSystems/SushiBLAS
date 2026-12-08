/**************************************************************************/
/* solve_launch.hpp                                                       */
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
 * @file solve_launch.hpp
 * @brief Declares SolveLaunch and the choice of how a block's solve is launched on a device.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/solve_local_memory.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_solve_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the right-hand-side vectors one work-group of a lane solve takes, at most.
             * @see kernels/README.md
             */
            inline constexpr std::size_t K_LANE_SOLVE_VECTORS = 64;

            /**
             * @brief Holds the right-hand-side vectors one work-group of a lane solve needs, at least.
             * @see kernels/README.md
             */
            inline constexpr std::size_t K_LANE_SOLVE_MIN_VECTORS = 32;

            /**
             * @brief Names the launch policy a block's solve takes.
             * @see kernels/README.md
             */
            enum class SolveLaunch : uint8_t
            {
                Group,  /**< One work-group per stream, a work-item per step. */
                Lanes,  /**< One work-group per group of vectors, a work-item per vector. */
                Serial  /**< One work-item per stream, the routine's serial launch. */
            };

            /**
             * @brief Tells whether a block's solve runs as one work-group per stream.
             * @param width Steps of the block; one work-item each.
             * @param wide_bytes Bytes of one running value, held per step in local memory.
             * @return True off a CPU when one work-group holds the block, its padded values fit
             *         solve_local_budget, and the groups of every stream are resident at once.
             * @see kernels/README.md
             */
            [[nodiscard]] inline bool solves_block_by_group(const Device::Profile& p,
                                                            int64_t streams, int64_t width,
                                                            std::size_t wide_bytes) noexcept
            {
                if (p.is_cpu || width < 2 || streams < 1)
                    return false;

                const std::size_t items = static_cast<std::size_t>(width);
                if (items > p.max_work_group_size ||
                    local_array_bytes(items, wide_bytes) > solve_local_budget(p))
                    return false;
                return static_cast<std::size_t>(streams) * items <= resident_work_items(p);
            }

            /** @brief Returns the vectors one work-group of a lane solve takes on a device. */
            [[nodiscard]] inline std::size_t lane_solve_vectors(const Device::Profile& p) noexcept
            {
                return (p.max_work_group_size < K_LANE_SOLVE_VECTORS) ? p.max_work_group_size
                                                                      : K_LANE_SOLVE_VECTORS;
            }

            /**
             * @brief Tells whether a block's solve runs as a work-group per group of vectors.
             * @return True on a device that is not a CPU, for K_LANE_SOLVE_MIN_VECTORS streams or
             *         more whose count times the width exceeds the resident work-items, when a
             *         work-group takes that many vectors and one row of the triangle fits in
             *         solve_local_budget.
             * @see kernels/README.md
             */
            [[nodiscard]] inline bool solves_block_by_lanes(const Device::Profile& p,
                                                            int64_t streams, int64_t width,
                                                            std::size_t element_bytes) noexcept
            {
                const int64_t fewest = static_cast<int64_t>(K_LANE_SOLVE_MIN_VECTORS);
                if (p.is_cpu || width < 2 || streams < fewest)
                    return false;
                if (lane_solve_vectors(p) < K_LANE_SOLVE_MIN_VECTORS)
                    return false;

                const std::size_t items =
                    static_cast<std::size_t>(streams) * static_cast<std::size_t>(width);
                return items > resident_work_items(p) && lane_panel_rows(p, width, element_bytes) > 0;
            }

            /**
             * @brief Chooses how a block's solve is launched on a device.
             * @return Group where solves_block_by_group holds and a panel column fits, Lanes where
             *         solves_block_by_lanes holds, Serial otherwise.
             * @see kernels/README.md
             */
            [[nodiscard]] inline SolveLaunch choose_solve_launch(const Device::Profile& p,
                                                                int64_t streams, int64_t width,
                                                                std::size_t wide_bytes,
                                                                std::size_t element_bytes) noexcept
            {
                if (solves_block_by_group(p, streams, width, wide_bytes) &&
                    group_panel_columns(p, width, wide_bytes, element_bytes) > 0)
                    return SolveLaunch::Group;
                if (solves_block_by_lanes(p, streams, width, element_bytes))
                    return SolveLaunch::Lanes;
                return SolveLaunch::Serial;
            }

            /**
             * @brief Tells whether a one-vector solve runs each block's solve and the update of
             *        the block before it in one launch.
             * @param blocks Blocks of the plan; one block has no update to fuse.
             * @return True for one stream of more than one block whose group solve the device takes.
             * @see kernels/README.md
             */
            [[nodiscard]] inline bool fuses_vector_update(const Device::Profile& p, int64_t streams,
                                                          int64_t blocks, int64_t width,
                                                          std::size_t wide_bytes,
                                                          std::size_t element_bytes) noexcept
            {
                return streams == 1 && blocks > 1 &&
                       choose_solve_launch(p, 1, width, wide_bytes, element_bytes) ==
                           SolveLaunch::Group;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
