/**************************************************************************/
/* csr_row_lanes.hpp                                                      */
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
 * @file csr_row_lanes.hpp
 * @brief Declares csr_row_lanes, the lanes of a sub-group that sum one row of a CSR product.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/DOMAIN_KERNELS.md
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Indexing
        {
            /** @brief Holds the fewest lanes a row takes; fewer give each row one item. */
            inline constexpr std::size_t K_CSR_FEWEST_ROW_LANES = 4;

            /** @brief Holds the entries of a row of mean length each lane sums. */
            inline constexpr int64_t K_CSR_ENTRIES_PER_LANE = 4;

            /**
             * @brief Returns the lanes that sum one row: the power of two at or above the mean
             *        length of @p rows rows holding @p nnz entries over K_CSR_ENTRIES_PER_LANE,
             *        at most @p sub_group.
             * @pre @p sub_group is a power of two and @p rows is above zero.
             */
            [[nodiscard]] constexpr std::size_t csr_row_lanes(int64_t nnz, int64_t rows,
                                                              std::size_t sub_group) noexcept
            {
                const int64_t mean = (nnz + rows - 1) / rows;
                const int64_t wanted = (mean + K_CSR_ENTRIES_PER_LANE - 1) / K_CSR_ENTRIES_PER_LANE;
                std::size_t lanes = 1;
                while (lanes < sub_group && static_cast<int64_t>(lanes) < wanted)
                    lanes <<= 1;
                return lanes;
            }
        } // namespace Indexing
    } // namespace Kernels
} // namespace SushiBLAS
