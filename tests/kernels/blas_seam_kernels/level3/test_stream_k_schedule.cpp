/**************************************************************************/
/* test_stream_k_schedule.cpp                                             */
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
 * @file test_stream_k_schedule.cpp
 * @brief Tests how a stream-K schedule shares the K tiles of a product among its workers.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/stream_k_schedule.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        using Kernels::StreamKSchedule;
        using Kernels::StreamKSegment;

        namespace
        {
            /** @brief Holds one make_stream_k_schedule call and the schedule it gives. */
            struct ScheduleRow
            {
                int64_t tiles;        /**< Output tiles. */
                int64_t k_tiles;      /**< K tiles of one output tile. */
                int64_t workers;      /**< Workers offered. */
                int64_t used;         /**< Workers the schedule takes. */
                int64_t shared_tiles; /**< Tiles it shares by K tile. */
            };
        } // namespace

        /** @brief Runs make_stream_k_schedule over products of one wave, of several and of few. */
        class Small_StreamKScheduleMake : public ::testing::TestWithParam<ScheduleRow>
        {

        };

        TEST_P(Small_StreamKScheduleMake, AllButTheLastFullWaveRunWholeAndNoWorkerIsIdle)
        {
            const ScheduleRow row = GetParam();
            const StreamKSchedule schedule =
                Kernels::make_stream_k_schedule(row.tiles, row.k_tiles, row.workers);

            EXPECT_EQ(schedule.workers, row.used);
            EXPECT_EQ(schedule.tiles, row.tiles);
            EXPECT_EQ(schedule.k_tiles, row.k_tiles);
            EXPECT_EQ(schedule.shared_tiles, row.shared_tiles);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_StreamKScheduleMake,
                                 ::testing::Values(ScheduleRow{18, 722, 160, 160, 18},
                                                   ScheduleRow{160, 10, 160, 160, 160},
                                                   ScheduleRow{350, 10, 160, 160, 190},
                                                   ScheduleRow{500, 10, 160, 160, 180},
                                                   ScheduleRow{2, 3, 160, 6, 2}));

        /** @brief Tests that a product with no tile, no K tile or no worker has no worker. */
        TEST(Small_StreamKScheduleEmpty, AnEmptyProductHasNoWorker)
        {
            EXPECT_FALSE(Kernels::make_stream_k_schedule(0, 10, 160).runs());
            EXPECT_FALSE(Kernels::make_stream_k_schedule(4, 0, 160).runs());
            EXPECT_FALSE(Kernels::make_stream_k_schedule(4, 10, 0).runs());
        }

        namespace
        {
            /** @brief Holds one worker of 4 sharing 3 tiles of 5 K tiles, and its first K tile. */
            struct RangeRow
            {
                int64_t worker; /**< The worker. */
                int64_t first;  /**< Its first shared K tile. */
            };
        } // namespace

        /** @brief Runs first_iteration over the workers of 15 shared K tiles on 4 workers. */
        class Small_StreamKScheduleRange : public ::testing::TestWithParam<RangeRow>
        {

        };

        TEST_P(Small_StreamKScheduleRange, WorkerWStartsAtWTimesTheSharedKTilesOverTheWorkers)
        {
            const RangeRow row = GetParam();
            const StreamKSchedule schedule{4, 3, 5, 3};

            EXPECT_EQ(schedule.first_iteration(row.worker), row.first);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_StreamKScheduleRange,
                                 ::testing::Values(RangeRow{0, 0}, RangeRow{1, 3}, RangeRow{2, 7},
                                                   RangeRow{3, 11}, RangeRow{4, 15}));

        TEST(Small_StreamKScheduleSegment, ARangeThatEntersATileMidwayEndsAtTheTileEdge)
        {
            const StreamKSchedule schedule{4, 3, 5, 3};

            const StreamKSegment segment = schedule.segment_at(3, 7);

            EXPECT_EQ(segment.tile, 0);
            EXPECT_EQ(segment.begin, 3);
            EXPECT_EQ(segment.end, 5);
            EXPECT_FALSE(segment.starts);
            EXPECT_TRUE(segment.ends);
        }

        TEST(Small_StreamKScheduleSegment, ARangeThatLeavesATileMidwayHoldsItsFirstKTileOnly)
        {
            const StreamKSchedule schedule{4, 3, 5, 3};

            const StreamKSegment segment = schedule.segment_at(5, 7);

            EXPECT_EQ(segment.tile, 1);
            EXPECT_EQ(segment.begin, 0);
            EXPECT_EQ(segment.end, 2);
            EXPECT_TRUE(segment.starts);
            EXPECT_FALSE(segment.ends);
        }

        namespace
        {
            /** @brief Holds one schedule, a worker of it, and the whole tiles that worker runs. */
            struct WholeRow
            {
                int64_t tiles;        /**< Output tiles. */
                int64_t shared_tiles; /**< Tiles shared by K tile. */
                int64_t worker;       /**< The worker. */
                int64_t whole;        /**< Whole tiles it runs. */
            };
        } // namespace

        /** @brief Runs whole_tiles over schedules of 160 workers. */
        class Small_StreamKScheduleWhole : public ::testing::TestWithParam<WholeRow>
        {

        };

        TEST_P(Small_StreamKScheduleWhole, EveryWorkerRunsOneTileOfEachFullWaveButTheLast)
        {
            const WholeRow row = GetParam();
            const StreamKSchedule schedule{160, row.tiles, 10, row.shared_tiles};

            EXPECT_EQ(schedule.whole_tiles(row.worker), row.whole);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_StreamKScheduleWhole,
                                 ::testing::Values(WholeRow{18, 18, 0, 0},
                                                   WholeRow{350, 190, 0, 1},
                                                   WholeRow{350, 190, 159, 1},
                                                   WholeRow{500, 180, 0, 2},
                                                   WholeRow{500, 180, 159, 2}));
    } // namespace Test
} // namespace SushiBLAS
