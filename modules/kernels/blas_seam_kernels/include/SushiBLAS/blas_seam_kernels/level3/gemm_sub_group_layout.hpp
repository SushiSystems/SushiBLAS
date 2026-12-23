/**************************************************************************/
/* gemm_sub_group_layout.hpp                                              */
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
 * @file gemm_sub_group_layout.hpp
 * @brief Declares which part of a GEMM tile each work-item of a sub-group owns.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Lays the sub-groups of a Rows x Cols work-group over the tile so that a sub-group
         *        holds 8 neighbouring columns: the lanes that read one 32-byte line together.
         *
         * The map is one to one over the work-group whatever width the device runs at.
         * @tparam Lanes A multiple of 8; @tparam Rows A multiple of Lanes / 8; @tparam Cols A
         *         multiple of 8.
         */
        template<int Lanes, int Rows, int Cols>
        struct SubGroupTileLayout
        {
            /** @brief Neighbouring columns one sub-group holds. */
            static constexpr int K_LANE_COLS = 8;

            /** @brief Neighbouring rows one sub-group holds. */
            static constexpr int K_LANE_ROWS = Lanes / K_LANE_COLS;

            static_assert(Lanes % K_LANE_COLS == 0 && K_LANE_ROWS > 0 &&
                              Rows % K_LANE_ROWS == 0 && Cols % K_LANE_COLS == 0,
                          "whole sub-group blocks cover the work-group");

            /** @brief Sub-groups side by side. */
            static constexpr int K_GROUP_COLS = Cols / K_LANE_COLS;

            /** @brief Returns the row of the work-group item @p tid owns. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int row_of(int tid) noexcept
            {
                const unsigned id = static_cast<unsigned>(tid);
                const unsigned group = id / static_cast<unsigned>(Lanes);
                const unsigned lane = id % static_cast<unsigned>(Lanes);
                return static_cast<int>(group / static_cast<unsigned>(K_GROUP_COLS) *
                                            static_cast<unsigned>(K_LANE_ROWS) +
                                        lane / static_cast<unsigned>(K_LANE_COLS));
            }

            /** @brief Returns the column of the work-group item @p tid owns. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int col_of(int tid) noexcept
            {
                const unsigned id = static_cast<unsigned>(tid);
                const unsigned group = id / static_cast<unsigned>(Lanes);
                const unsigned lane = id % static_cast<unsigned>(Lanes);
                return static_cast<int>(group % static_cast<unsigned>(K_GROUP_COLS) *
                                            static_cast<unsigned>(K_LANE_COLS) +
                                        lane % static_cast<unsigned>(K_LANE_COLS));
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
