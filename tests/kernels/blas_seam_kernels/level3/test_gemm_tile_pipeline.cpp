/**************************************************************************/
/* test_gemm_tile_pipeline.cpp                                            */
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
 * @file test_gemm_tile_pipeline.cpp
 * @brief Tests that each GEMM pipeline calls its fetch at the points its brief states.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_pipeline.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Counts how often a fetch is called. */
            class FetchCounter final
            {
                public:
                    /** @brief Returns the callable a pipeline calls to load a tile. */
                    [[nodiscard]] auto fetch()
                    {
                        return [this]() { ++calls_; };
                    }

                    /** @brief Returns how many times the fetch was called. */
                    [[nodiscard]] int calls() const noexcept { return calls_; }

                private:
                    /// @brief Calls so far.
                    int calls_ = 0;
            };
        } // namespace

        TEST(Small_GemmTilePipeline, StagedLoadsOnlyBeforeTheDeposit)
        {
            FetchCounter first;
            FetchCounter deposit;
            FetchCounter published;

            Kernels::GemmStagedPipeline::before_first_tile(true, first.fetch());
            Kernels::GemmStagedPipeline::before_deposit(deposit.fetch());
            Kernels::GemmStagedPipeline::after_publish(true, published.fetch());

            EXPECT_EQ(first.calls(), 0);
            EXPECT_EQ(deposit.calls(), 1);
            EXPECT_EQ(published.calls(), 0);
        }

        TEST(Small_GemmTilePipeline, PrefetchedLoadsTheFirstTileWhenTheLaunchHasOne)
        {
            FetchCounter with_tile;
            FetchCounter without_tile;

            Kernels::GemmPrefetchedPipeline::before_first_tile(true, with_tile.fetch());
            Kernels::GemmPrefetchedPipeline::before_first_tile(false, without_tile.fetch());

            EXPECT_EQ(with_tile.calls(), 1);
            EXPECT_EQ(without_tile.calls(), 0);
        }

        TEST(Small_GemmTilePipeline, PrefetchedLoadsTheNextTileOnlyWhenOneFollows)
        {
            FetchCounter with_next;
            FetchCounter without_next;

            Kernels::GemmPrefetchedPipeline::after_publish(true, with_next.fetch());
            Kernels::GemmPrefetchedPipeline::after_publish(false, without_next.fetch());

            EXPECT_EQ(with_next.calls(), 1);
            EXPECT_EQ(without_next.calls(), 0);
        }

        TEST(Small_GemmTilePipeline, PrefetchedLoadsNothingBeforeTheDeposit)
        {
            FetchCounter deposit;

            Kernels::GemmPrefetchedPipeline::before_deposit(deposit.fetch());

            EXPECT_EQ(deposit.calls(), 0);
        }
    } // namespace Test
} // namespace SushiBLAS
