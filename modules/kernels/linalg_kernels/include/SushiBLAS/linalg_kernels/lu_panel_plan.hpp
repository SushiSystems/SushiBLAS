/**************************************************************************/
/* lu_panel_plan.hpp                                                      */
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
 * @file lu_panel_plan.hpp
 * @brief Declares lu_panel_width, which sizes the panel the blocked LU factor stages locally.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVERS_AND_SIGNAL.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Indexing
        {
            /** @brief Holds the widest panel of columns the blocked factor stages at once. */
            inline constexpr std::size_t K_LU_PANEL_WIDTH = 32;

            /** @brief Holds the work-group the blocked factor gives one matrix. */
            inline constexpr std::size_t K_LU_BLOCKED_GROUP = 256;

            /** @brief Holds the rows and the columns of the cells one work-item updates at once. */
            inline constexpr std::size_t K_LU_TILE = 4;

            /** @brief Holds the work-items the trailing update lays across one row of tiles. */
            inline constexpr std::size_t K_LU_TILE_COLUMNS = 16;

            /**
             * @brief Returns the local bytes of the blocked factor: the panel of @p n rows padded
             *        to one more column than @p width, the partials of @p group work-items and
             *        the panel's pivot rows.
             */
            [[nodiscard]] constexpr std::size_t lu_panel_local_bytes(
                std::size_t n, std::size_t width, std::size_t group,
                std::size_t element_bytes) noexcept
            {
                return n * (width + 1) * element_bytes +
                       group * (element_bytes + sizeof(std::uint32_t)) +
                       width * sizeof(std::uint32_t);
            }

            /**
             * @brief Returns the widest panel, at most K_LU_PANEL_WIDTH, @p n and @p group columns,
             *        whose local bytes fit @p local_bytes.
             * @return Zero when no panel fits or @p n is zero; the rank-one factor then runs.
             */
            [[nodiscard]] constexpr std::size_t lu_panel_width(
                std::size_t n, std::size_t group, std::size_t element_bytes,
                std::size_t local_bytes) noexcept
            {
                for (std::size_t width = std::min({K_LU_PANEL_WIDTH, n, group}); width > 0;
                     --width)
                {
                    if (lu_panel_local_bytes(n, width, group, element_bytes) <= local_bytes)
                        return width;
                }
                return 0;
            }
        } // namespace Indexing
    } // namespace Kernels
} // namespace SushiBLAS
