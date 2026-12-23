/**************************************************************************/
/* test_strip_solve_plan.cpp                                              */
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
 * @file test_strip_solve_plan.cpp
 * @brief Tests which diagonal blocks solves_block_by_strips takes and the group it launches.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/strip_solve_plan.hpp>

#include "solve_profiles.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the bytes of a float running value and element.
            constexpr std::size_t K_FLOAT_BYTES = 4;

            /// @brief Holds the bytes of a double running value and element.
            constexpr std::size_t K_DOUBLE_BYTES = 8;
        } // namespace

        /// @brief Tests that a 128-step block takes 32 strips of 16 work-items each.
        TEST(Small_StripSolvePlan, ABlockOfOneHundredTwentyEightStepsTakesFiveHundredTwelveItems)
        {
            EXPECT_EQ(SK::strip_solve_items(128), std::size_t{512});
        }

        /// @brief Tests that a block whose width is not a whole number of strips rounds up.
        TEST(Small_StripSolvePlan, APartialLastStripTakesItsOwnItems)
        {
            EXPECT_EQ(SK::strip_solve_items(105), std::size_t{27 * 16});
        }

        /// @brief Tests that the local memory holds the packed triangle and two strips.
        TEST(Small_StripSolvePlan, TheLocalMemoryHoldsThePackedTriangleAndTwoStrips)
        {
            EXPECT_EQ(SK::strip_solve_local_bytes(64, K_FLOAT_BYTES, K_FLOAT_BYTES),
                      std::size_t{(64 * 65 / 2 + 2 * 4 * 32) * K_FLOAT_BYTES});
        }

        /// @brief Tests that a float block of 128 steps is solved by strips on the GPU profile.
        TEST(Small_StripSolvePlan, AFloatBlockOfOneHundredTwentyEightStepsIsSolvedByStrips)
        {
            EXPECT_TRUE(SK::solves_block_by_strips(local_profile(false), 128, K_FLOAT_BYTES,
                                                   K_FLOAT_BYTES));
        }

        /// @brief Tests that a double block whose packed triangle overflows the budget is not.
        TEST(Small_StripSolvePlan, ADoubleBlockOverTheLocalBudgetIsNotSolvedByStrips)
        {
            EXPECT_FALSE(SK::solves_block_by_strips(local_profile(false), 128, K_DOUBLE_BYTES,
                                                    K_DOUBLE_BYTES));
        }

        /// @brief Tests that a block wider than the widest strip block is not solved by strips.
        TEST(Small_StripSolvePlan, ABlockWiderThanOneHundredTwentyEightStepsIsNotSolvedByStrips)
        {
            EXPECT_FALSE(SK::solves_block_by_strips(local_profile(false), 129, K_FLOAT_BYTES,
                                                    K_FLOAT_BYTES));
        }

        /// @brief Tests that a CPU device keeps the lane solve.
        TEST(Small_StripSolvePlan, ACPUDeviceDoesNotSolveByStrips)
        {
            EXPECT_FALSE(SK::solves_block_by_strips(local_profile(true), 64, K_FLOAT_BYTES,
                                                    K_FLOAT_BYTES));
        }
    } // namespace Test
} // namespace SushiBLAS
