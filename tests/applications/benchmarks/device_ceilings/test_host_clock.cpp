/**************************************************************************/
/* test_host_clock.cpp                                                    */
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
 * @file test_host_clock.cpp
 * @brief Tests the time host_nanoseconds gives a piece of work.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <chrono>
#include <cstdint>

#include <gtest/gtest.h>

#include <host_clock.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The time the scripted clock shows, in nanoseconds.
            std::int64_t g_time = 0;

            /** @brief Returns the scripted time. */
            std::chrono::steady_clock::time_point scripted_now()
            {
                return std::chrono::steady_clock::time_point(std::chrono::nanoseconds(g_time));
            }
        } // namespace

        TEST(Small_HostClock, TheTimeIsWhatPassedWhileTheWorkRan)
        {
            g_time = 1000;

            const std::uint64_t taken =
                Ceilings::host_nanoseconds([]() { g_time += 250; }, &scripted_now);

            EXPECT_EQ(taken, std::uint64_t{250});
        }

    } // namespace Test
} // namespace SushiBLAS
