/**************************************************************************/
/* test_ticketed_launch.cpp                                               */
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
 * @file test_ticketed_launch.cpp
 * @brief Tests how a launch whose groups wait on smaller tickets is sized.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/ticketed_launch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a profile that does or does not promise work-group progress. */
            [[nodiscard]] Device::Profile progress_profile(bool guaranteed)
            {
                Device::Profile profile;
                profile.supports_group_progress = guaranteed;
                return profile;
            }
        } // namespace

        TEST(Small_TicketedLaunch, AGuaranteedDeviceRunsOneGroupATicketWithoutAskingResidency)
        {
            int asked = 0;

            const Launch::TicketedLaunch launch = Launch::plan_ticketed_launch(
                progress_profile(true), 64, [&] { ++asked; return std::size_t{8}; });

            EXPECT_EQ(launch.groups, 64U);
            EXPECT_FALSE(launch.root_synchronised);
            EXPECT_EQ(asked, 0);
        }

        TEST(Small_TicketedLaunch, ADeviceWithoutAGuaranteeRunsItsResidentGroupsRootSynchronised)
        {
            const Launch::TicketedLaunch launch = Launch::plan_ticketed_launch(
                progress_profile(false), 64, [] { return std::size_t{40}; });

            EXPECT_EQ(launch.groups, 40U);
            EXPECT_TRUE(launch.root_synchronised);
        }

        TEST(Small_TicketedLaunch, FewerTicketsThanResidentGroupsRunOneGroupATicket)
        {
            const Launch::TicketedLaunch launch = Launch::plan_ticketed_launch(
                progress_profile(false), 10, [] { return std::size_t{40}; });

            EXPECT_EQ(launch.groups, 10U);
            EXPECT_TRUE(launch.root_synchronised);
        }

        TEST(Small_TicketedLaunch, ADeviceThatCannotCountItsResidentGroupsRunsNoGroup)
        {
            const Launch::TicketedLaunch launch = Launch::plan_ticketed_launch(
                progress_profile(false), 64, [] { return std::size_t{0}; });

            EXPECT_EQ(launch.groups, 0U);
        }

        TEST(Small_TicketedLaunch, NoTicketsRunNoGroup)
        {
            const Launch::TicketedLaunch launch = Launch::plan_ticketed_launch(
                progress_profile(true), 0, [] { return std::size_t{40}; });

            EXPECT_EQ(launch.groups, 0U);
        }
    } // namespace Test
} // namespace SushiBLAS
