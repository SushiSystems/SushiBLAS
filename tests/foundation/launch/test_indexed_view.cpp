/**************************************************************************/
/* test_indexed_view.cpp                                                  */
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
 * @file test_indexed_view.cpp
 * @brief Tests the reads of an indexed view and an index match view.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/indexed_view.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a 3 x 2 table, row-major: row r holds 10 * r and 10 * r + 1. */
            constexpr float K_TABLE[6] = {0.0f, 1.0f, 10.0f, 11.0f, 20.0f, 21.0f};

            /** @brief Holds the index of each output row, the last one outside the table. */
            constexpr int32_t K_INDEX[3] = {2, 0, 3};
        } // namespace

        /** @brief Tests that an indexed view along axis 0 reads the row the index names. */
        TEST(Small_IndexedView, AlongAxis0ReadsTheRowTheIndexNames)
        {
            const Launch::IndexedView<float, int32_t, 0> view{
                K_TABLE, Launch::ElementView<2>{{3, 2}, {2, 1}}, K_INDEX, 1};

            EXPECT_EQ(view.read({0, 1}), 21.0f);
        }

        /** @brief Tests that an index outside the selected axis reads zero. */
        TEST(Small_IndexedView, AnIndexOutsideTheAxisReadsZero)
        {
            const Launch::IndexedView<float, int32_t, 0> view{
                K_TABLE, Launch::ElementView<2>{{3, 2}, {2, 1}}, K_INDEX, 1};

            EXPECT_EQ(view.read({2, 0}), 0.0f);
        }

        /** @brief Tests that an indexed view along axis 1 reads the column the index names in its row. */
        TEST(Small_IndexedView, AlongAxis1ReadsTheColumnTheIndexNames)
        {
            const int32_t columns[3] = {1, 0, 1};
            const Launch::IndexedView<float, int32_t, 1> view{
                K_TABLE, Launch::ElementView<2>{{3, 2}, {2, 1}}, columns, 1};

            EXPECT_EQ(view.read({2, 0}), 21.0f);
        }

        /** @brief Tests that a column selection read at a rank-1 position reads the column the index names in that row. */
        TEST(Small_IndexedView, AlongAxis1ARank1ReadTakesTheRowFromItsOnlyCoordinate)
        {
            const int32_t columns[3] = {1, 0, 1};
            const Launch::IndexedView<float, int32_t, 1> view{
                K_TABLE, Launch::ElementView<2>{{3, 2}, {2, 1}}, columns, 1};

            EXPECT_EQ(view.read(std::array<int64_t, 1>{1}), 10.0f);
        }

        /** @brief Tests that an index match view is true only at the column the index names. */
        TEST(Small_IndexedView, IndexMatchIsTrueOnlyAtTheNamedColumn)
        {
            const Launch::IndexMatchView<int32_t, 1> view{K_INDEX, 1};

            EXPECT_TRUE(view.read({1, 0}));
            EXPECT_FALSE(view.read({1, 1}));
        }
    } // namespace Test
} // namespace SushiBLAS
