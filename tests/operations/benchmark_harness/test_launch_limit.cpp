/**************************************************************************/
/* test_launch_limit.cpp                                                  */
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
 * @file test_launch_limit.cpp
 * @brief Tests LaunchLimit and take_launch_limit over launch times written by hand.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/benchmark_harness/launch_limit.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The work of a solve of one vector at an order.
            double squared(int64_t order)
            {
                return static_cast<double>(order) * static_cast<double>(order);
            }

            /// @brief Launch times by order, and the orders that were launched.
            struct ScriptedLaunches
            {
                    std::map<int64_t, double> seconds; /**< Time of a launch at each order. */
                    std::vector<int64_t> launched;     /**< Orders launched, in turn. */

                    /** @brief Records a launch at order and returns its time. */
                    double operator()(int64_t order)
                    {
                        launched.push_back(order);
                        return seconds.at(order);
                    }
            };

            /// @brief Estimates an order 4096 launch under a limit of half a second.
            std::optional<double> estimate(ScriptedLaunches& launches)
            {
                const Bench::LaunchLimit limit(0.5);
                return limit.estimate_over(
                    512, 4096, [&](int64_t order) { return launches(order); }, squared);
            }
        } // namespace

        /// @brief Tests that a launch whose time grows with its work alone is kept.
        TEST(Small_LaunchLimit, KeepsALaunchEstimatedUnderTheLimit)
        {
            ScriptedLaunches launches{{{512, 0.001}, {1024, 0.004}, {2048, 0.016}}, {}};

            EXPECT_FALSE(estimate(launches).has_value());
            EXPECT_EQ(launches.launched, (std::vector<int64_t>{512, 512, 1024, 2048}));
        }

        /// @brief Tests that the estimate at the first order stops every larger launch.
        TEST(Small_LaunchLimit, LaunchesNoLargerOrderOnceTheEstimateIsOverTheLimit)
        {
            ScriptedLaunches launches{{{512, 0.01}}, {}};

            const std::optional<double> over = estimate(launches);

            ASSERT_TRUE(over.has_value());
            EXPECT_DOUBLE_EQ(*over, 0.64);
            EXPECT_EQ(launches.launched, (std::vector<int64_t>{512, 512}));
        }

        /// @brief Tests that the largest order launched sets the time of a unit of work.
        TEST(Small_LaunchLimit, ScalesTheLargestLaunchTimedByItsWork)
        {
            ScriptedLaunches launches{{{512, 0.001}, {1024, 0.001}, {2048, 0.25}}, {}};

            const std::optional<double> over = estimate(launches);

            ASSERT_TRUE(over.has_value());
            EXPECT_DOUBLE_EQ(*over, 1.0);
            EXPECT_EQ(launches.launched, (std::vector<int64_t>{512, 512, 1024, 2048}));
        }

        /// @brief Tests that a limit of zero keeps a launch and times nothing.
        TEST(Small_LaunchLimit, ALimitOfZeroKeepsEveryLaunch)
        {
            ScriptedLaunches launches;

            const std::optional<double> over = Bench::LaunchLimit().estimate_over(
                512, 4096, [&](int64_t order) { return launches(order); }, squared);

            EXPECT_FALSE(over.has_value());
            EXPECT_TRUE(launches.launched.empty());
        }

        /// @brief Tests that the limit argument leaves argv and sets the limit in seconds.
        TEST(Small_LaunchLimit, TakingTheLimitLeavesTheOtherArguments)
        {
            char program[] = "bench";
            char argument[] = "--max-launch-ms=250";
            char size[] = "64";
            char* arguments[] = {program, argument, size};
            int count = 3;

            const Bench::LaunchLimit limit = Bench::take_launch_limit(count, arguments, 0.5);

            ASSERT_EQ(count, 2);
            EXPECT_STREQ(arguments[1], "64");
            EXPECT_DOUBLE_EQ(limit.seconds(), 0.25);
        }

        /// @brief Tests that a value that is no whole number of milliseconds is refused.
        TEST(Small_LaunchLimit, RefusesAValueThatIsNoNumberOfMilliseconds)
        {
            char program[] = "bench";
            char argument[] = "--max-launch-ms=2s";
            char* arguments[] = {program, argument};
            int count = 2;

            EXPECT_THROW(static_cast<void>(Bench::take_launch_limit(count, arguments, 0.5)),
                         std::invalid_argument);
        }
    } // namespace Test
} // namespace SushiBLAS
