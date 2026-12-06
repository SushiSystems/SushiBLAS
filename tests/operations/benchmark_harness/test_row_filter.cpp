/**************************************************************************/
/* test_row_filter.cpp                                                      */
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

/**
 * @file test_row_filter.cpp
 * @brief Tests RowFilter and take_row_filter.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/benchmark_harness/row_filter.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Tests that a filter of no text keeps every row.
        TEST(Small_RowFilter, AFilterOfNoTextKeepsEveryRow)
        {
            EXPECT_TRUE(Bench::RowFilter().wants("trsv b=128"));
        }

        /// @brief Tests that a row is kept when its label contains a text of the filter.
        TEST(Small_RowFilter, KeepsARowWhoseLabelContainsAText)
        {
            const Bench::RowFilter filter(std::vector<std::string>{"b=128", "trsm r="});

            EXPECT_TRUE(filter.wants("trsv b=128"));
            EXPECT_TRUE(filter.wants("trsm r=8"));
        }

        /// @brief Tests that a row is dropped when its label contains no text of the filter.
        TEST(Small_RowFilter, DropsARowWhoseLabelContainsNoText)
        {
            const Bench::RowFilter filter(std::vector<std::string>{"b=128"});

            EXPECT_FALSE(filter.wants("trsv b=n"));
        }

        /// @brief Tests that the filter arguments leave argv and the others keep their order.
        TEST(Small_RowFilter, TakingTheFilterLeavesTheOtherArgumentsInOrder)
        {
            char program[] = "bench";
            char first[] = "64";
            char only[] = "--only=trsv";
            char second[] = "1024";
            char* arguments[] = {program, first, only, second};
            int count = 4;

            const Bench::RowFilter filter = Bench::take_row_filter(count, arguments);

            ASSERT_EQ(count, 3);
            EXPECT_STREQ(arguments[1], "64");
            EXPECT_STREQ(arguments[2], "1024");
            EXPECT_TRUE(filter.wants("trsv"));
            EXPECT_FALSE(filter.wants("trmv"));
        }

        /// @brief Tests that arguments without a filter give a filter that keeps every row.
        TEST(Small_RowFilter, ArgumentsWithoutAFilterKeepEveryRow)
        {
            char program[] = "bench";
            char size[] = "64";
            char* arguments[] = {program, size};
            int count = 2;

            const Bench::RowFilter filter = Bench::take_row_filter(count, arguments);

            EXPECT_EQ(count, 2);
            EXPECT_TRUE(filter.wants("anything"));
        }
    } // namespace Test
} // namespace SushiBLAS
