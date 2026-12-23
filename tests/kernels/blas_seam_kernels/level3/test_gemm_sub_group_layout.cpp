/**************************************************************************/
/* test_gemm_sub_group_layout.cpp                                         */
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
 * @file test_gemm_sub_group_layout.cpp
 * @brief Tests that every sub-group width gives each work-item one place of a GEMM tile.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <set>
#include <utility>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_sub_group_layout.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::SubGroupTileLayout;

            /** @brief Returns the distinct places inside a Rows x Cols group its items own. */
            template<int Lanes, int Rows, int Cols>
            [[nodiscard]] std::size_t places()
            {
                using Layout = SubGroupTileLayout<Lanes, Rows, Cols>;
                std::set<std::pair<int, int>> seen;
                for (int tid = 0; tid < Rows * Cols; ++tid)
                {
                    const int row = Layout::row_of(tid);
                    const int col = Layout::col_of(tid);
                    if (row >= 0 && row < Rows && col >= 0 && col < Cols)
                        seen.emplace(row, col);
                }
                return seen.size();
            }

            /** @brief Returns the distinct rows and columns the first sub-group owns. */
            template<int Lanes>
            [[nodiscard]] std::pair<std::size_t, std::size_t> first_sub_group_extent()
            {
                using Layout = SubGroupTileLayout<Lanes, 16, 16>;
                std::set<int> rows;
                std::set<int> cols;
                for (int tid = 0; tid < Lanes; ++tid)
                {
                    rows.insert(Layout::row_of(tid));
                    cols.insert(Layout::col_of(tid));
                }
                return {rows.size(), cols.size()};
            }
        } // namespace

        /** @brief Tests that the items of a 16 x 16 group own distinct places at every width. */
        TEST(Small_GemmSubGroupLayout, TheItemsOwnDistinctPlacesAtEveryWidth)
        {
            EXPECT_EQ((places<8, 16, 16>()), std::size_t{256});
            EXPECT_EQ((places<16, 16, 16>()), std::size_t{256});
            EXPECT_EQ((places<32, 16, 16>()), std::size_t{256});
            EXPECT_EQ((places<64, 16, 16>()), std::size_t{256});
        }

        /** @brief Tests that a sub-group owns 8 neighbouring columns at every width. */
        TEST(Small_GemmSubGroupLayout, ASubGroupOwnsEightColumnsAtEveryWidth)
        {
            EXPECT_EQ(first_sub_group_extent<16>(),
                      (std::pair<std::size_t, std::size_t>{2, 8}));
            EXPECT_EQ(first_sub_group_extent<32>(),
                      (std::pair<std::size_t, std::size_t>{4, 8}));
            EXPECT_EQ(first_sub_group_extent<64>(),
                      (std::pair<std::size_t, std::size_t>{8, 8}));
        }

        /** @brief Tests a warp of 32 lanes against hand values. */
        TEST(Small_GemmSubGroupLayout, AWarpLiesFourRowsByEightColumns)
        {
            using Layout = SubGroupTileLayout<32, 16, 16>;

            // Item 45 is lane 13 of warp 1: row 13 / 8 of its block, column 8 + 13 % 8.
            EXPECT_EQ(Layout::row_of(45), 1);
            EXPECT_EQ(Layout::col_of(45), 13);
            // Item 64 opens warp 2, the second row of warps.
            EXPECT_EQ(Layout::row_of(64), 4);
            EXPECT_EQ(Layout::col_of(64), 0);
        }
    } // namespace Test
} // namespace SushiBLAS
