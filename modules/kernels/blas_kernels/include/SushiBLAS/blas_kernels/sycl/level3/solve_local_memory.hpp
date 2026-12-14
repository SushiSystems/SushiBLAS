/**************************************************************************/
/* solve_local_memory.hpp                                                 */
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
 * @file solve_local_memory.hpp
 * @brief Declares the local memory a group solve and a lane solve request, and the panels that fit.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the columns of a group solve's panel, and the rows of a lane solve's
             *        panel, at most.
             * @see kernels/README.md
             */
            inline constexpr int64_t K_SOLVE_PANEL = 32;

            /**
             * @brief Holds the bytes each local array of a solve launch is counted as padded to.
             * @see kernels/README.md
             */
            inline constexpr std::size_t K_LOCAL_ARRAY_ALIGNMENT = 16;

            /**
             * @brief Holds the bytes of a device's reported local memory a solve plan leaves to
             *        the backend.
             * @see kernels/README.md
             */
            inline constexpr std::size_t K_LOCAL_MEMORY_RESERVE = 1024;

            /**
             * @brief Holds the elements of the two local arrays a group solve allocates.
             * @see kernels/README.md
             */
            struct GroupSolveLocal
            {
                std::size_t solved = 0; /**< Running values of the wide type, one per step. */
                std::size_t panel = 0;  /**< Staged coefficients, columns + 1 per step. */
            };

            /** @brief Returns the bytes a local array of count elements takes, padded to K_LOCAL_ARRAY_ALIGNMENT. */
            [[nodiscard]] constexpr std::size_t local_array_bytes(std::size_t count,
                                                                  std::size_t element_bytes) noexcept
            {
                const std::size_t bytes = count * element_bytes;
                return (bytes + K_LOCAL_ARRAY_ALIGNMENT - 1) / K_LOCAL_ARRAY_ALIGNMENT *
                       K_LOCAL_ARRAY_ALIGNMENT;
            }

            /** @brief Returns the elements a group solve of width steps and columns staged columns allocates. */
            [[nodiscard]] constexpr GroupSolveLocal group_solve_local(int64_t width,
                                                                      int64_t columns) noexcept
            {
                const std::size_t items = (width > 0) ? static_cast<std::size_t>(width) : 0;
                const std::size_t pitch = (columns > 0) ? static_cast<std::size_t>(columns) + 1 : 1;
                return GroupSolveLocal{items, items * pitch};
            }

            /**
             * @brief Returns the local bytes a group solve, fused or not, requests: both arrays,
             *        each padded.
             * @param wide_bytes Bytes of one running value.
             * @param element_bytes Bytes of one stored coefficient.
             * @see kernels/README.md
             */
            [[nodiscard]] constexpr std::size_t group_solve_local_bytes(
                int64_t width, int64_t columns, std::size_t wide_bytes,
                std::size_t element_bytes) noexcept
            {
                const GroupSolveLocal local = group_solve_local(width, columns);
                return local_array_bytes(local.solved, wide_bytes) +
                       local_array_bytes(local.panel, element_bytes);
            }

            /** @brief Returns the elements a lane solve staging rows rows of padded (width + 1) coefficients allocates. */
            [[nodiscard]] constexpr std::size_t lane_solve_local(int64_t rows, int64_t width) noexcept
            {
                const std::size_t r = (rows > 0) ? static_cast<std::size_t>(rows) : 0;
                const std::size_t pitch = (width > 0) ? static_cast<std::size_t>(width) + 1 : 0;
                return r * pitch;
            }

            /**
             * @brief Returns the local bytes a lane solve requests: its one panel, padded.
             * @see kernels/README.md
             */
            [[nodiscard]] constexpr std::size_t lane_solve_local_bytes(
                int64_t rows, int64_t width, std::size_t element_bytes) noexcept
            {
                return local_array_bytes(lane_solve_local(rows, width), element_bytes);
            }

            /**
             * @brief Returns the local bytes a solve launch may request on a device: its reported
             *        local memory less K_LOCAL_MEMORY_RESERVE, rounded down to whole padded arrays.
             * @see kernels/README.md
             */
            [[nodiscard]] inline std::size_t solve_local_budget(const Device::Profile& p) noexcept
            {
                if (p.local_mem_bytes <= K_LOCAL_MEMORY_RESERVE)
                    return 0;
                return (p.local_mem_bytes - K_LOCAL_MEMORY_RESERVE) / K_LOCAL_ARRAY_ALIGNMENT *
                       K_LOCAL_ARRAY_ALIGNMENT;
            }

            /**
             * @brief Returns the columns of the triangle a group solve stages at once.
             * @param width Steps of the block; one work-item, one solved value and one panel row each.
             * @param element_bytes Bytes of one stored coefficient; a panel row holds columns + 1.
             * @return The most columns, at most K_SOLVE_PANEL and width, whose
             *         group_solve_local_bytes fit solve_local_budget; zero when none does.
             * @see kernels/README.md
             */
            [[nodiscard]] inline int64_t group_panel_columns(const Device::Profile& p,
                                                             int64_t width, std::size_t wide_bytes,
                                                             std::size_t element_bytes) noexcept
            {
                if (width < 1 || element_bytes == 0)
                    return 0;

                const std::size_t budget = solve_local_budget(p);
                const std::size_t items = static_cast<std::size_t>(width);
                const std::size_t solved = local_array_bytes(items, wide_bytes);
                if (solved >= budget)
                    return 0;
                const int64_t pitch =
                    static_cast<int64_t>((budget - solved) / (items * element_bytes));
                const int64_t most = (width < K_SOLVE_PANEL) ? width : K_SOLVE_PANEL;
                if (pitch <= 1)
                    return 0;
                return (pitch - 1 < most) ? pitch - 1 : most;
            }

            /**
             * @brief Returns the rows of the triangle a lane solve stages at once.
             * @param width Steps of the block; a staged row holds width coefficients.
             * @return The most rows, at most K_SOLVE_PANEL and width, whose lane_solve_local_bytes
             *         fit solve_local_budget; zero when one row does not.
             * @see kernels/README.md
             */
            [[nodiscard]] inline int64_t lane_panel_rows(const Device::Profile& p, int64_t width,
                                                         std::size_t element_bytes) noexcept
            {
                if (width < 1 || element_bytes == 0)
                    return 0;

                const std::size_t pitch = static_cast<std::size_t>(width) + 1;
                const int64_t rows = static_cast<int64_t>(
                    solve_local_budget(p) / (pitch * element_bytes));
                const int64_t most = (width < K_SOLVE_PANEL) ? width : K_SOLVE_PANEL;
                return (rows < most) ? rows : most;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
