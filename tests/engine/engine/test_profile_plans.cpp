/**************************************************************************/
/* test_profile_plans.cpp                                                 */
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
 * @file test_profile_plans.cpp
 * @brief Tests that ProfilePlans keeps one plan per device Profile.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/engine/profile_plans.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds a cache and counts the plans it makes. */
        class Small_ProfilePlans : public ::testing::Test
        {
            protected:
                /** @brief Returns the plan for @p profile, counting each plan made. */
                [[nodiscard]] int plan_for(const Device::Profile& profile)
                {
                    return plans.plan_for(profile,
                                          [this](const Device::Profile& seen)
                                          {
                                              ++made;
                                              return seen.compute_units;
                                          });
                }

                /// @brief The cache under test.
                ProfilePlans<int> plans;

                /// @brief How many plans the cache made.
                std::size_t made = 0;
        };

        TEST_F(Small_ProfilePlans, TheSameProfileGetsTheSamePlanMadeOnce)
        {
            Device::Profile profile;
            profile.compute_units = 4;

            const int first = plan_for(profile);
            const int second = plan_for(profile);

            EXPECT_EQ(first, second);
            EXPECT_EQ(made, std::size_t{1});
        }

        TEST_F(Small_ProfilePlans, AnotherProfileGetsItsOwnPlan)
        {
            Device::Profile small;
            small.compute_units = 4;
            Device::Profile large;
            large.compute_units = 64;

            EXPECT_EQ(plan_for(small), 4);
            EXPECT_EQ(plan_for(large), 64);
            EXPECT_EQ(plans.size(), std::size_t{2});
        }
    } // namespace Test
} // namespace SushiBLAS
