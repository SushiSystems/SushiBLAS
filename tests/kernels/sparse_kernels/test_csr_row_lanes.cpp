/**************************************************************************/
/* test_csr_row_lanes.cpp                                                 */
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
 * @file test_csr_row_lanes.cpp
 * @brief Tests the lanes of a sub-group that sum one CSR row, on the host.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/sparse_kernels/csr_row_lanes.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace Indexing = Kernels::Indexing;

        TEST(Small_CsrRowLanes, SixteenEntriesARowTakeFourLanesOfFourEntries)
        {
            EXPECT_EQ(Indexing::csr_row_lanes(16 << 20, 1 << 20, 32), std::size_t{4});
        }

        TEST(Small_CsrRowLanes, AQuarterMeanBetweenPowersOfTwoTakesTheOneAboveIt)
        {
            // A mean of 20 entries wants 5 lanes of four.
            EXPECT_EQ(Indexing::csr_row_lanes(60, 3, 32), std::size_t{8});
        }

        TEST(Small_CsrRowLanes, ARowLongerThanTheSubGroupTakesTheWholeSubGroup)
        {
            EXPECT_EQ(Indexing::csr_row_lanes(100, 1, 32), std::size_t{32});
        }

        TEST(Small_CsrRowLanes, AnEmptyMatrixTakesOneLaneARow)
        {
            EXPECT_EQ(Indexing::csr_row_lanes(0, 10, 32), std::size_t{1});
        }

        /** @brief Runs the rule at one sub-group width. */
        class Small_CsrRowLanesAtWidth : public ::testing::TestWithParam<std::size_t>
        {

        };

        TEST_P(Small_CsrRowLanesAtWidth, ALongRowTakesTheWholeSubGroupAndNoMore)
        {
            EXPECT_EQ(Indexing::csr_row_lanes(100000, 1, GetParam()), GetParam());
        }

        TEST_P(Small_CsrRowLanesAtWidth, ARowOfSixteenEntriesTakesFourLanes)
        {
            EXPECT_EQ(Indexing::csr_row_lanes(160, 10, GetParam()), std::size_t{4});
        }

        INSTANTIATE_TEST_SUITE_P(Widths, Small_CsrRowLanesAtWidth,
                                 ::testing::Values(std::size_t{8}, std::size_t{16},
                                                   std::size_t{32}, std::size_t{64}));
    } // namespace Test
} // namespace SushiBLAS
