/**************************************************************************/
/* test_split_maps.cpp                                                    */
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
 * @file test_split_maps.cpp
 * @brief Tests the range maps of split_maps.hpp against the bytes a hand-worked part touches.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/launch/split_maps.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Rows [1, 3) of an axis.
            const SushiRuntime::SplitPart K_PART{0, 1, 3, 0, 1};

            /// @brief A float matrix in slot 2, 8 bytes into its allocation, lines of 10 elements.
            const Launch::MatrixPlace K_ROW_LINES{2, 8, 4, 10, true};
        } // namespace

        /** @brief Tests that rows of a row-major matrix are one window of columns per row. */
        TEST(Small_SplitMaps, RowsOfRowLinesAreAWindowPerRow)
        {
            const SushiRuntime::OperandMap map = Launch::rows_map(K_ROW_LINES, 6);

            EXPECT_EQ(map.operand, std::uint32_t{2});
            EXPECT_EQ(map.map.region_of(K_PART), (SushiRuntime::ByteRuns{8 + 40, 24, 40, 2}));
        }

        /** @brief Tests that rows of a column-major matrix are one run per column. */
        TEST(Small_SplitMaps, RowsOfColumnLinesAreARunPerColumn)
        {
            Launch::MatrixPlace place = K_ROW_LINES;
            place.rows_are_lines = false;

            const SushiRuntime::OperandMap map = Launch::rows_map(place, 6);

            EXPECT_EQ(map.map.region_of(K_PART), (SushiRuntime::ByteRuns{8 + 4, 8, 40, 6}));
        }

        /** @brief Tests that columns of a row-major matrix are one run per row. */
        TEST(Small_SplitMaps, ColumnsOfRowLinesAreARunPerRow)
        {
            const SushiRuntime::OperandMap map = Launch::columns_map(K_ROW_LINES, 5);

            EXPECT_EQ(map.map.region_of(K_PART), (SushiRuntime::ByteRuns{8 + 4, 8, 40, 5}));
        }

        /** @brief Tests that a whole operand runs from the allocation's base to its last element. */
        TEST(Small_SplitMaps, AWholeOperandEndsAtItsLastElement)
        {
            // 3 rows of 6: the last element is (2 * 10 + 5), the 26th, after 8 bytes.
            const SushiRuntime::OperandMap map = Launch::whole_map(K_ROW_LINES, 3, 6);

            EXPECT_EQ(map.map.region_of(K_PART), (SushiRuntime::ByteRuns{0, 8 + 26 * 4, 8 + 26 * 4, 1}));
        }

        /** @brief Tests that a contiguous vector part is one band. */
        TEST(Small_SplitMaps, AContiguousVectorPartIsOneBand)
        {
            const SushiRuntime::OperandMap map = Launch::elements_map(1, 16, 8, 1);

            EXPECT_EQ(map.map.region_of(K_PART), (SushiRuntime::ByteRuns{16 + 8, 16, 16, 1}));
        }

        /** @brief Tests that a strided vector part is one element per increment. */
        TEST(Small_SplitMaps, AStridedVectorPartIsAnElementPerIncrement)
        {
            const SushiRuntime::OperandMap map = Launch::elements_map(1, 0, 4, 3);

            EXPECT_EQ(map.map.region_of(K_PART), (SushiRuntime::ByteRuns{12, 4, 12, 2}));
        }
    } // namespace Test
} // namespace SushiBLAS
