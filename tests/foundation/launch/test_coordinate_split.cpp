/**************************************************************************/
/* test_coordinate_split.cpp                                              */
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
 * @file test_coordinate_split.cpp
 * @brief Tests split_flat against the coordinates a row-major listing gives.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/coordinate_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tests that the last axis of a rank-4 split moves fastest. */
        TEST(Small_CoordinateSplit, SplitFlatPutsTheLastAxisFastest)
        {
            // 2 x 3 x 4 x 5: flat 87 is ((1 * 3 + 1) * 4 + 1) * 5 + 2.
            const std::array<int64_t, 4> at = Launch::split_flat<4>(87, {2, 3, 4, 5});

            EXPECT_EQ(at, (std::array<int64_t, 4>{1, 1, 1, 2}));
        }

        /** @brief Tests that the last position of a rank-2 grid splits into the last row and column. */
        TEST(Small_CoordinateSplit, SplitFlatGivesTheLastPositionOfARank2Grid)
        {
            const std::array<int64_t, 2> at = Launch::split_flat<2>(11, {3, 4});

            EXPECT_EQ(at, (std::array<int64_t, 2>{2, 3}));
        }

        /** @brief Tests that a rank-1 split returns the flat index unchanged. */
        TEST(Small_CoordinateSplit, SplitFlatOfRank1IsTheIndexItself)
        {
            const std::array<int64_t, 1> at = Launch::split_flat<1>(41, {50});

            EXPECT_EQ(at[0], 41);
        }
    } // namespace Test
} // namespace SushiBLAS
