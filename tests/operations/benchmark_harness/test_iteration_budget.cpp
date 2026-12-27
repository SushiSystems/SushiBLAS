/**************************************************************************/
/* test_iteration_budget.cpp                                              */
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
 * @file test_iteration_budget.cpp
 * @brief Tests when a benchmark row stops warming up and stops being timed.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/benchmark_harness/iteration_budget.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Two warm-ups, then three to five timed ones in 2 s.
            constexpr Bench::IterationBudget K_BUDGET{2, 3, 5, 2.0};
        } // namespace

        TEST(Small_IterationBudget, AFastRowIsTimedItsMostIterations)
        {
            EXPECT_TRUE(K_BUDGET.times_on(4, 0.1));
            EXPECT_FALSE(K_BUDGET.times_on(5, 0.1));
        }

        TEST(Small_IterationBudget, ASlowRowIsTimedItsFewestIterations)
        {
            EXPECT_TRUE(K_BUDGET.times_on(2, 60.0));
            EXPECT_FALSE(K_BUDGET.times_on(3, 60.0));
        }
    } // namespace Test
} // namespace SushiBLAS
