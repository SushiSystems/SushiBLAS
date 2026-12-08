/**************************************************************************/
/* test_block_walk.cpp                                                    */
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
 * @file test_block_walk.cpp
 * @brief Tests the blocks, spans and reached steps a BlockWalk names.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/block_walk.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a walk of sixteen steps in four blocks, its reach and its direction. */
            struct WalkRow
            {
                int64_t reach;        /**< Later steps one solved step is subtracted from. */
                bool forward;         /**< Whether the blocks run top down. */
                int64_t pass;         /**< The pass whose block is asked for. */
                int64_t block_first;  /**< The expected first step of that block. */
                int64_t span_first;   /**< The expected first step of passes [pass, pass + 2). */
                int64_t span_last;    /**< One past their expected last step. */
                int64_t reached_first; /**< The expected first step that span reaches past itself. */
                int64_t reached_count; /**< The expected steps it reaches. */
            };

            /** @brief Returns the walk of sixteen steps in blocks of four. */
            [[nodiscard]] Kernels::SYCL::Detail::BlockWalk walk_of(const WalkRow& row) noexcept
            {
                return Kernels::SYCL::Detail::BlockWalk{4, 4, 16, row.reach, row.forward};
            }
        } // namespace

        /// @brief Walks sixteen steps in blocks of four, one direction, reach and pass at a time.
        class Small_BlockWalk : public ::testing::TestWithParam<WalkRow> {};

        /// @brief Tests that a pass names its block in solve order and a span of two passes covers both blocks.
        TEST_P(Small_BlockWalk, TwoPassesSpanTheirBlocksInSolveOrder)
        {
            const WalkRow& row = GetParam();
            const Kernels::Indexing::StepRange span = walk_of(row).span(row.pass, row.pass + 2);
            EXPECT_EQ(row.block_first, walk_of(row).block(row.pass).first);
            EXPECT_EQ(row.span_first, span.first);
            EXPECT_EQ(row.span_last, span.last);
        }

        /// @brief Tests that a span reaches the nearest steps of the whole system past it, at most its reach.
        TEST_P(Small_BlockWalk, ASpanReachesTheNearestStepsPastIt)
        {
            const WalkRow& row = GetParam();
            const Kernels::SYCL::Detail::BlockWalk walk = walk_of(row);
            const Kernels::Indexing::TrailingRange reached =
                walk.reached(walk.span(row.pass, row.pass + 2), Kernels::Indexing::StepRange{0, 16});
            EXPECT_EQ(row.reached_first, reached.first);
            EXPECT_EQ(row.reached_count, reached.count);
        }

        // Forward pass 1 spans [4, 12) and reaches [12, 16); backward pass 0 spans [8, 16) and reaches [0, 8).
        INSTANTIATE_TEST_SUITE_P(Walks, Small_BlockWalk,
                                 ::testing::Values(WalkRow{16, true, 1, 4, 4, 12, 12, 4},
                                                   WalkRow{2, true, 0, 0, 0, 8, 8, 2},
                                                   WalkRow{16, false, 0, 12, 8, 16, 0, 8},
                                                   WalkRow{2, false, 1, 8, 4, 12, 2, 2},
                                                   WalkRow{16, true, 2, 8, 8, 16, 16, 0}));
    } // namespace Test
} // namespace SushiBLAS
