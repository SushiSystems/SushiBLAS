/**************************************************************************/
/* test_working_set_sizes.cpp                                             */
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
 * @file test_working_set_sizes.cpp
 * @brief Tests the sizes a sweep of the memory hierarchy visits.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <working_set_sizes.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_WorkingSetSizes, EachSizeIsTwiceTheOneBefore)
        {
            EXPECT_EQ(Ceilings::working_set_sizes(100000U),
                      (std::vector<std::uint64_t>{16384U, 32768U, 65536U}));
        }

        TEST(Small_WorkingSetSizes, TheLargestSizeIsVisitedWhenItIsAPowerOfTwo)
        {
            EXPECT_EQ(Ceilings::working_set_sizes(65536U).back(), std::uint64_t{65536});
        }

        TEST(Small_WorkingSetSizes, ALimitBelowTheSmallestSetStillGivesIt)
        {
            EXPECT_EQ(Ceilings::working_set_sizes(1U), (std::vector<std::uint64_t>{16384U}));
        }
    } // namespace Test
} // namespace SushiBLAS
