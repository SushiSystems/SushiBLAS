/**************************************************************************/
/* test_matrix_policy_facts.cpp                                           */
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
 * @file test_matrix_policy_facts.cpp
 * @brief Tests the local memory a policy that stages whole tiles states for each block.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_facts.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_MatrixPolicyFacts, StagedLinesOfBothTilesAreCountedForEachBlock)
        {
            // Three stages of (M + N) lines of 32 halves, for 128 x 64 and for 64 x 64.
            constexpr Kernels::MatrixPolicyFacts facts = Kernels::staged_policy_facts(800, 3, 32);

            EXPECT_EQ(facts.large_bytes, std::size_t{36864});
            EXPECT_EQ(facts.small_bytes, std::size_t{24576});
        }

        TEST(Small_MatrixPolicyFacts, AStagedPolicyKeepsItsImageAndAsksForNoBlockLoad)
        {
            constexpr Kernels::MatrixPolicyFacts facts = Kernels::staged_policy_facts(750, 2, 32);

            EXPECT_EQ(facts.first_image_arch, 750);
            EXPECT_FALSE(facts.block_2d_loads);
        }
    } // namespace Test
} // namespace SushiBLAS
