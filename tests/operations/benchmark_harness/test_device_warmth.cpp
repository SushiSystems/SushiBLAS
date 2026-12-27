/**************************************************************************/
/* test_device_warmth.cpp                                                 */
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
 * @file test_device_warmth.cpp
 * @brief Tests when a DeviceWarmth is the current one of a program.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>
#include <SushiBLAS/benchmark_harness/device_warmth.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_DeviceWarmth, ItIsTheCurrentOneWhileItLives)
        {
            Engine engine(TestEnvironment::runtime());
            {
                const Bench::DeviceWarmth warmth(TestEnvironment::runtime(), engine);
                EXPECT_NE(Bench::DeviceWarmth::current(), nullptr);
            }

            EXPECT_EQ(Bench::DeviceWarmth::current(), nullptr);
        }

        TEST(Medium_DeviceWarmth, ItTellsTheBestSpeedOfWhatItWarmed)
        {
            Engine engine(TestEnvironment::runtime());
            Bench::ProductRate best;
            {
                const Bench::DeviceWarmth warmth(TestEnvironment::runtime(), engine,
                                                 [&](const Bench::ProductRate& told)
                {
                    best = told;
                });
                static_cast<void>(Bench::DeviceWarmth::current()->warm());
            }

            EXPECT_GT(best.operations_per_second, 0.0);
            EXPECT_GE(best.order, 512);
        }

        TEST(Medium_DeviceWarmth, OneThatWarmedNothingTellsNothing)
        {
            Engine engine(TestEnvironment::runtime());
            bool told = false;
            {
                const Bench::DeviceWarmth warmth(TestEnvironment::runtime(), engine,
                                                 [&](const Bench::ProductRate&) { told = true; });
            }

            EXPECT_FALSE(told);
        }

        TEST(Small_DeviceWarmth, OneWithoutADeviceIsNotTheCurrentOne)
        {
            const Bench::DeviceWarmth warmth;

            EXPECT_EQ(Bench::DeviceWarmth::current(), nullptr);
        }
    } // namespace Test
} // namespace SushiBLAS
