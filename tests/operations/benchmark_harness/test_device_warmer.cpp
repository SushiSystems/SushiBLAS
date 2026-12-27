/**************************************************************************/
/* test_device_warmer.cpp                                                 */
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
 * @file test_device_warmer.cpp
 * @brief Tests when a DeviceWarmer takes a device for warm.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/benchmark_harness/device_warmer.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Settles in 3 s, gives up after 5 s and is content with 90 % of the best.
            constexpr Bench::WarmthPolicy K_POLICY{3.0, 5.0, 0.9};

            /** @brief Runs scripted bursts on a clock that they alone move on. */
            struct ScriptedDevice
            {
                std::vector<double> bursts; /**< What each burst takes, in seconds. */
                std::size_t runs = 0;       /**< Counts the bursts run so far. */
                double time = 0.0;          /**< The time in seconds. */

                /** @brief Returns a warmer that works this device. */
                Bench::DeviceWarmer warmer()
                {
                    return Bench::DeviceWarmer(
                        [this]
                        {
                            const double burst = bursts.at(runs++);
                            time += burst;
                            return burst;
                        },
                        [this] { return time; }, K_POLICY);
                }
            };
        } // namespace

        TEST(Small_DeviceWarmer, TheFirstWarmUpWorksForTheSettlingTime)
        {
            ScriptedDevice device{{1.0, 1.0, 1.0}};
            Bench::DeviceWarmer warmer = device.warmer();

            EXPECT_TRUE(warmer.warm());

            EXPECT_EQ(device.runs, 3U);
        }

        TEST(Small_DeviceWarmer, ADeviceStillAtFullSpeedIsWorkedOnce)
        {
            ScriptedDevice device{{1.0, 1.0, 1.0, 1.05}};
            Bench::DeviceWarmer warmer = device.warmer();
            warmer.warm();

            EXPECT_TRUE(warmer.warm());

            EXPECT_EQ(device.runs, 4U);
        }

        TEST(Small_DeviceWarmer, ADeviceThatSlowedDownIsWorkedUntilItIsBack)
        {
            // A lowered clock stays where it is for a while, so equal bursts are no sign of warmth.
            ScriptedDevice device{{1.0, 1.0, 1.0, 2.0, 2.0, 1.0}};
            Bench::DeviceWarmer warmer = device.warmer();
            warmer.warm();

            EXPECT_TRUE(warmer.warm());

            EXPECT_EQ(device.runs, 6U);
        }

        TEST(Small_DeviceWarmer, ADeviceThatStaysSlowIsReported)
        {
            ScriptedDevice device{{1.0, 1.0, 1.0, 2.0, 2.0, 2.0}};
            Bench::DeviceWarmer warmer = device.warmer();
            warmer.warm();

            EXPECT_FALSE(warmer.warm());
        }

        TEST(Small_DeviceWarmer, ADeviceThatStayedSlowIsNotWaitedForAgain)
        {
            ScriptedDevice device{{1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 2.0}};
            Bench::DeviceWarmer warmer = device.warmer();
            warmer.warm();
            warmer.warm();

            EXPECT_FALSE(warmer.warm());

            EXPECT_EQ(device.runs, 7U);
        }

        TEST(Small_DeviceWarmer, ADeviceThatComesBackLaterIsWarm)
        {
            ScriptedDevice device{{1.0, 1.0, 1.0, 2.0, 2.0, 2.0, 1.0}};
            Bench::DeviceWarmer warmer = device.warmer();
            warmer.warm();
            warmer.warm();

            EXPECT_TRUE(warmer.warm());
        }

        TEST(Small_DeviceWarmer, ADeviceThatSlowedDownIsNoLongerWarm)
        {
            ScriptedDevice device{{1.0, 1.0, 1.0, 2.0}};
            Bench::DeviceWarmer warmer = device.warmer();
            warmer.warm();

            EXPECT_FALSE(warmer.is_still_warm());
        }

        TEST(Small_DeviceWarmer, ADeviceAtFullSpeedIsStillWarmAfterOneBurst)
        {
            ScriptedDevice device{{1.0, 1.0, 1.0, 1.05}};
            Bench::DeviceWarmer warmer = device.warmer();
            warmer.warm();

            EXPECT_TRUE(warmer.is_still_warm());

            EXPECT_EQ(device.runs, 4U);
        }

        TEST(Small_DeviceWarmer, NoWarmerCountsAsWarm)
        {
            EXPECT_TRUE(Bench::warm_device(nullptr));
        }
    } // namespace Test
} // namespace SushiBLAS
