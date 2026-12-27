/**************************************************************************/
/* test_outer_groups.cpp                                                  */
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
 * @file test_outer_groups.cpp
 * @brief Tests that an outer extent is folded within the group limit and that a batch is submitted in ordered runs.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/outer_groups.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds one outer extent and its hand-worked fold. */
            struct FoldRow
            {
                std::size_t extent; /**< The extent to launch. */
                std::size_t outer;  /**< The launched extent. */
                std::size_t copies; /**< The indices one launched index covers. */
            };

            /** @brief Holds what one submission was asked to run. */
            struct SubmittedRun
            {
                std::int64_t first;               /**< The first batch entry. */
                std::int64_t entries;             /**< The batch entries. */
                std::vector<sycl::event> waits;   /**< The events it depends on. */
                sycl::event event;                /**< The event it returned. */
            };

            /** @brief Submits count entries in runs of most and returns every run, with the event of the call last. */
            [[nodiscard]] std::vector<SubmittedRun> runs_of(std::int64_t count, std::int64_t most,
                                                            const std::vector<sycl::event>& deps)
            {
                std::vector<SubmittedRun> runs;
                const sycl::event last = Launch::Detail::submit_in_batches(
                    count, most, deps,
                    [&](std::int64_t first, std::int64_t entries,
                        const std::vector<sycl::event>& after)
                    {
                        runs.push_back({first, entries, after, sycl::event()});
                        return runs.back().event;
                    });
                runs.push_back({count, 0, {}, last});
                return runs;
            }
        } // namespace

        /// @brief Folds one outer extent at a time.
        class Small_OuterFold : public ::testing::TestWithParam<FoldRow>
        {

        };

        TEST_P(Small_OuterFold, TheFoldCoversTheExtentWithinTheGroupLimit)
        {
            const FoldRow row = GetParam();

            const Launch::Detail::OuterFold fold = Launch::Detail::fold_outer(row.extent);

            EXPECT_EQ(fold.outer, row.outer);
            EXPECT_EQ(fold.copies, row.copies);
        }

        // A CUDA grid takes 65,535: 70,000 = 2 x 35,000, 131,071 = 3 x 43,690 + 1, 1,048,576 = 17 x 61,680 + 16.
        INSTANTIATE_TEST_SUITE_P(, Small_OuterFold,
                                 ::testing::Values(FoldRow{1, 1, 1}, FoldRow{65535, 65535, 1},
                                                   FoldRow{65536, 32768, 2},
                                                   FoldRow{70000, 35000, 2},
                                                   FoldRow{131071, 43691, 3},
                                                   FoldRow{1048576, 61681, 17}));

        TEST(Small_SubmitInBatches, ABatchWithinTheMostIsOneRunAfterItsDependencies)
        {
            const sycl::event before;

            const std::vector<SubmittedRun> runs = runs_of(10, 10, {before});

            ASSERT_EQ(runs.size(), std::size_t{2});
            EXPECT_EQ(runs[0].first, 0);
            EXPECT_EQ(runs[0].entries, 10);
            EXPECT_EQ(runs[0].waits, (std::vector<sycl::event>{before}));
            EXPECT_EQ(runs[1].event, runs[0].event);
        }

        TEST(Small_SubmitInBatches, ALargerBatchRunsInOrderAndReturnsTheLastEvent)
        {
            const std::vector<SubmittedRun> runs = runs_of(25, 10, {});

            ASSERT_EQ(runs.size(), std::size_t{4});
            EXPECT_EQ(runs[1].first, 10);
            EXPECT_EQ(runs[1].entries, 10);
            EXPECT_EQ(runs[1].waits, (std::vector<sycl::event>{runs[0].event}));
            EXPECT_EQ(runs[2].first, 20);
            EXPECT_EQ(runs[2].entries, 5);
            EXPECT_EQ(runs[2].waits, (std::vector<sycl::event>{runs[1].event}));
            EXPECT_EQ(runs[3].event, runs[2].event);
        }
    } // namespace Test
} // namespace SushiBLAS
