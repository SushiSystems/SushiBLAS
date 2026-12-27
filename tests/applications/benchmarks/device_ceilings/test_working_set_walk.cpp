/**************************************************************************/
/* test_working_set_walk.cpp                                              */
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
 * @file test_working_set_walk.cpp
 * @brief Tests the order a work-group reads the runs of a working set in
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstdint>
#include <set>

#include <gtest/gtest.h>

#include <working_set_walk.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the runs a group visits in one round over the set. */
            std::set<std::uint64_t> visited(std::uint64_t group, std::uint64_t runs)
            {
                std::set<std::uint64_t> seen;
                std::uint64_t run = Ceilings::first_run(group, runs);
                for (std::uint64_t i = 0; i < runs; ++i)
                {
                    seen.insert(run);
                    run = Ceilings::next_run(run, group, runs);
                }
                return seen;
            }
        } // namespace

        TEST(Small_WorkingSetWalk, AGroupReadsEveryRunOnceBeforeItReadsOneAgain)
        {
            EXPECT_EQ(visited(0, 64).size(), 64U);
            EXPECT_EQ(visited(639, 64).size(), 64U);
            EXPECT_EQ(visited(17, 8192).size(), 8192U);
        }

        TEST(Small_WorkingSetWalk, ASetOfOneRunIsReadOverAndOver)
        {
            EXPECT_EQ(Ceilings::first_run(5, 1), 0U);
            EXPECT_EQ(Ceilings::next_run(0, 5, 1), 0U);
        }

        TEST(Small_WorkingSetWalk, TwoGroupsAtTheSameRunGoOnToDifferentOnes)
        {
            EXPECT_NE(Ceilings::next_run(3, 1, 64), Ceilings::next_run(3, 2, 64));
        }

        TEST(Small_WorkingSetWalk, NoMoreGroupsAreResidentThanTheDeviceHoldsItemsFor)
        {
            EXPECT_EQ(Ceilings::resident_groups(4096, 256, 65536), 256U);
            EXPECT_EQ(Ceilings::resident_groups(640, 256, 1U << 20U), 640U);
            EXPECT_EQ(Ceilings::resident_groups(640, 256, 100), 1U);
        }

        TEST(Small_WorkingSetWalk, EveryGroupIsResidentWhenTheDeviceDoesNotSay)
        {
            EXPECT_EQ(Ceilings::resident_groups(640, 256, 0), 640U);
        }

        TEST(Small_WorkingSetWalk, APowerOfTwoIsRoundedDownAndNeverZero)
        {
            EXPECT_EQ(Ceilings::power_of_two_at_most(256), 256U);
            EXPECT_EQ(Ceilings::power_of_two_at_most(255), 128U);
            EXPECT_EQ(Ceilings::power_of_two_at_most(0), 1U);
        }
    } // namespace Test
} // namespace SushiBLAS
