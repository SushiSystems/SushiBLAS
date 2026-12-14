/**************************************************************************/
/* triangle_index.hpp                                                     */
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
 * @file triangle_index.hpp
 * @brief Declares the stored-triangle test and the row order of the triangular sparse kernels, shared by the host and the device.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Indexing
        {
            /**
             * @brief Returns whether entry (row, col) lies strictly inside the stored triangle:
             *        below the diagonal for a lower one, above it for an upper one.
             */
            [[nodiscard]] constexpr bool in_stored_triangle(bool lower, int64_t col,
                                                            int64_t row) noexcept
            {
                return lower ? col < row : col > row;
            }

            /**
             * @brief Returns the row a substitution visits at a step: `step` counting up, or
             *        `n - 1 - step` counting down.
             * @param ascending Whether the rows are visited from row 0.
             * @pre step lies in [0, n).
             */
            [[nodiscard]] constexpr int64_t ordered_row(int64_t step, int64_t n,
                                                        bool ascending) noexcept
            {
                return ascending ? step : n - 1 - step;
            }

            /** @brief Holds independent Kahn DAG level-sets of a triangular CSR matrix. */
            struct SptrsvLevels
            {
                std::vector<int64_t> level_offsets; /**< Start index of each level in level_rows (`levels + 1` entries). */
                std::vector<int64_t> level_rows;    /**< Row indices grouped by independent DAG level. */

                /** @brief Number of sequential levels. */
                [[nodiscard]] std::size_t level_count() const noexcept
                {
                    return level_offsets.size() > 1 ? level_offsets.size() - 1 : 0;
                }
            };

            /**
             * @brief Partitions rows `[0, n)` of a triangular CSR pattern into independent Kahn
             *        DAG level-sets so every row within a level can execute in parallel.
             * @param lower True for lower triangular (`col < row`), false for upper (`col > row`).
             */
            template<typename Index>
            [[nodiscard]] inline SptrsvLevels build_sptrsv_levels(
                bool lower, int64_t n, const Index* row_offsets, const Index* column_indices,
                int64_t first_index = 0)
            {
                SptrsvLevels out;
                if (n <= 0)
                    return out;

                const std::size_t count = static_cast<std::size_t>(n);
                std::vector<int64_t> depth(count, 0);
                int64_t max_depth = 0;

                // Lower rows depend only on smaller indices; upper rows depend only on larger indices.
                for (int64_t step = 0; step < n; ++step)
                {
                    const int64_t row = ordered_row(step, n, lower);
                    int64_t d = 0;
                    const int64_t begin = static_cast<int64_t>(row_offsets[row]) - first_index;
                    const int64_t end = static_cast<int64_t>(row_offsets[row + 1]) - first_index;
                    for (int64_t k = begin; k < end; ++k)
                    {
                        const int64_t col = static_cast<int64_t>(column_indices[k]) - first_index;
                        if (col >= 0 && col < n && in_stored_triangle(lower, col, row))
                        {
                            const int64_t dep = depth[static_cast<std::size_t>(col)] + 1;
                            if (dep > d)
                                d = dep;
                        }
                    }
                    depth[static_cast<std::size_t>(row)] = d;
                    if (d > max_depth)
                        max_depth = d;
                }

                const std::size_t levels = static_cast<std::size_t>(max_depth + 1);
                out.level_offsets.assign(levels + 1, 0);
                for (std::size_t row = 0; row < count; ++row)
                    ++out.level_offsets[static_cast<std::size_t>(depth[row]) + 1];
                for (std::size_t l = 1; l <= levels; ++l)
                    out.level_offsets[l] += out.level_offsets[l - 1];

                out.level_rows.resize(count);
                std::vector<int64_t> cursor = out.level_offsets;
                for (int64_t row = 0; row < n; ++row)
                {
                    const std::size_t l = static_cast<std::size_t>(depth[static_cast<std::size_t>(row)]);
                    out.level_rows[static_cast<std::size_t>(cursor[l]++)] = row;
                }
                return out;
            }
        }
    }
}
