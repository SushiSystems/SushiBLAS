/**************************************************************************/
/* test_staged_row.cpp                                                    */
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
 * @file test_staged_row.cpp
 * @brief Tests chunk_steps, the mask that names the steps a StagedRow holds.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace SK = Kernels::SYCL;

        /// @brief Tests that the mask holds the steps from the first up to the last.
        TEST(Small_ChunkSteps, HoldsTheStepsFromTheFirstUpToTheLast)
        {
            EXPECT_EQ(SK::chunk_steps(2, 5), std::uint64_t{0b11100});
        }

        /// @brief Tests that a whole chunk of 64 steps sets every bit.
        TEST(Small_ChunkSteps, AWholeChunkOfSixtyFourStepsSetsEveryBit)
        {
            EXPECT_EQ(SK::chunk_steps(0, 64), ~std::uint64_t{0});
        }

        /// @brief Tests that a range that ends before it starts, even at step 64, holds no step.
        TEST(Small_ChunkSteps, ARangeThatEndsBeforeItStartsHoldsNoStep)
        {
            EXPECT_EQ(SK::chunk_steps(5, 2), std::uint64_t{0});
            EXPECT_EQ(SK::chunk_steps(64, 64), std::uint64_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS
