/**************************************************************************/
/* test_steady_clock.cpp                                                  */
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
 * @file test_steady_clock.cpp
 * @brief Tests that SteadyClock counts seconds and never runs backwards.
 * @author Mustafa Garip
 */

#include <chrono>

#include <gtest/gtest.h>

#include <SushiBLAS/benchmark_harness/steady_clock.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_SteadyClock, ItShowsTheSecondsOfTheSteadyClock)
        {
            const std::chrono::duration<double> before =
                std::chrono::steady_clock::now().time_since_epoch();

            const double shown = Bench::SteadyClock{}();

            const std::chrono::duration<double> after =
                std::chrono::steady_clock::now().time_since_epoch();
            EXPECT_GE(shown, before.count());
            EXPECT_LE(shown, after.count());
        }
    } // namespace Test
} // namespace SushiBLAS
