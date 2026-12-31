/**************************************************************************/
/* test_selection.cpp                                                     */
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
 * @file test_selection.cpp
 * @brief Tests outranks, is_in_top_k and select_rows_in_order against hand values.
 * @author Mustafa Garip
 */

#include <limits>
#include <vector>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/index_kernels/selection.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_Selection, ALargerValueAndThenALowerPositionRankFirst)
        {
            EXPECT_TRUE(Kernels::outranks(2.0, 1.0, false));
            EXPECT_FALSE(Kernels::outranks(1.0, 2.0, true));
            EXPECT_TRUE(Kernels::outranks(1.0, 1.0, true));
            EXPECT_FALSE(Kernels::outranks(1.0, 1.0, false));
        }

        TEST(Small_Selection, ANaNRanksAboveANumberAndByPositionAmongNaNs)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            EXPECT_TRUE(Kernels::outranks(nan, 9.0, false));
            EXPECT_FALSE(Kernels::outranks(9.0, nan, true));
            EXPECT_TRUE(Kernels::outranks(nan, nan, true));
            EXPECT_FALSE(Kernels::outranks(nan, nan, false));
        }

        TEST(Small_Selection, TopKTakesTheNaNsOfARowFirstAndInTheirOrder)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const std::vector<double> row{5.0, nan, 7.0, nan};
            EXPECT_TRUE(Kernels::is_in_top_k(row.data(), 1, 4, 1, 1));
            EXPECT_FALSE(Kernels::is_in_top_k(row.data(), 1, 4, 3, 1));
            EXPECT_TRUE(Kernels::is_in_top_k(row.data(), 1, 4, 3, 2));
            EXPECT_FALSE(Kernels::is_in_top_k(row.data(), 1, 4, 2, 2));
            EXPECT_TRUE(Kernels::is_in_top_k(row.data(), 1, 4, 2, 3));
        }

        TEST(Small_Selection, TopKCountsTheElementsThatRankBefore)
        {
            const std::vector<double> row{3.0, 1.0, 3.0, 2.0};
            EXPECT_TRUE(Kernels::is_in_top_k(row.data(), 1, 4, 0, 1));
            EXPECT_FALSE(Kernels::is_in_top_k(row.data(), 1, 4, 2, 1));
            EXPECT_TRUE(Kernels::is_in_top_k(row.data(), 1, 4, 2, 2));
            EXPECT_FALSE(Kernels::is_in_top_k(row.data(), 1, 4, 1, 3));
            EXPECT_FALSE(Kernels::is_in_top_k(row.data(), 1, 4, 0, 0));
        }

        TEST(Small_Selection, SelectRowsFillsAscendingThenTheRowCount)
        {
            const std::vector<double> mask{0.0, 2.0, 0.0, -1.0};
            std::vector<int32_t> index(3, -9);
            int32_t count = -9;

            Kernels::select_rows_in_order(mask.data(), 4, 1, index.data(), 3, 1, &count);

            EXPECT_EQ(index, (std::vector<int32_t>{1, 3, 4}));
            EXPECT_EQ(count, 2);
        }
    } // namespace Test
} // namespace SushiBLAS
