/**************************************************************************/
/* test_element_view.cpp                                                  */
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
 * @file test_element_view.cpp
 * @brief Tests the offsets and counts of an element view and the reads of its typed form.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/element_view.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tests that an offset is the sum of each coordinate times its stride. */
        TEST(Small_ElementView, OffsetSumsEachCoordinateTimesItsStride)
        {
            const Launch::ElementView<3> view{{2, 3, 4}, {100, 10, 1}};

            EXPECT_EQ(view.offset({1, 2, 3}), 123);
        }

        /** @brief Tests that a zero stride reads the same element at every position of its axis. */
        TEST(Small_ElementView, ZeroStrideBroadcastsItsAxis)
        {
            const float values[3] = {1.0f, 2.0f, 3.0f};
            const auto view = Launch::strided_view<const float, 2>(values, {4, 3}, {0, 1});

            EXPECT_EQ(view.read({0, 2}), 3.0f);
            EXPECT_EQ(view.read({3, 2}), 3.0f);
        }

        /** @brief Tests that the count of a view is the product of its extents. */
        TEST(Small_ElementView, CountIsTheProductOfTheExtents)
        {
            const Launch::ElementView<4> view{{2, 3, 4, 5}, {0, 0, 0, 0}};

            EXPECT_EQ(view.count(), 120);
        }

        /** @brief Tests that a contiguous view reaches element i at base plus i. */
        TEST(Small_ElementView, ContiguousViewReadsElementIAtBasePlusI)
        {
            const int values[4] = {7, 8, 9, 10};
            const Launch::ContiguousView<const int> view = Launch::contiguous_view(values, 4);

            EXPECT_EQ(&view.at({2}), values + 2);
        }
    } // namespace Test
} // namespace SushiBLAS
