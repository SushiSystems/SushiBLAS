/**************************************************************************/
/* test_grid_barrier.cpp                                                  */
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
 * @file test_grid_barrier.cpp
 * @brief Tests that the groups of a launch see every group's writes after a GridBarrier.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/launch/grid_barrier.hpp>
#include <SushiBLAS/launch/ticketed_launch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds the work-items of one group. */
            inline constexpr std::size_t K_ITEMS = 64;

            /** @brief Holds the groups the test launches when the device holds them at once. */
            inline constexpr std::uint32_t K_GROUPS = 4;

            /** @brief Holds the rounds of one launch, each ended by the barrier. */
            inline constexpr std::uint32_t K_ROUNDS = 50;

            /**
             * @brief Makes group g write round r's value r * groups + g + 1, meet the others,
             *        then sum every group's value of that round.
             */
            struct RoundsKernel
            {
                std::uint32_t* counter; /**< The arrival count, zero at the start. */
                std::uint32_t groups;   /**< Groups of the launch. */
                std::uint32_t* values;  /**< values[r * groups + g] is written by group g. */
                std::uint32_t* sums;    /**< sums[r * groups + g] is what group g summed. */

                /** @brief Runs every round of the item's group. */
                void operator()(sycl::nd_item<1> item) const
                {
                    const sycl::group<1> group = item.get_group();
                    const auto g = static_cast<std::uint32_t>(item.get_group(0));
                    Launch::GridBarrier barrier(counter, groups);
                    for (std::uint32_t r = 0; r < K_ROUNDS; ++r)
                    {
                        if (group.leader())
                            values[r * groups + g] = r * groups + g + 1U;
                        barrier.arrive_and_wait(group);
                        if (group.leader())
                        {
                            std::uint32_t total = 0;
                            for (std::uint32_t h = 0; h < groups; ++h)
                                total += values[r * groups + h];
                            sums[r * groups + g] = total;
                        }
                    }
                    barrier.finish(group);
                }
            };

            /** @brief Holds the counter, the values and the sums of one launch. */
            class Rounds
            {
                public:
                    /** @brief Allocates a zero counter and the arrays on @p queue's device. */
                    explicit Rounds(sycl::queue& queue)
                        : queue_(queue), counter_(queue, std::vector<std::uint32_t>(1, 0U)),
                          values_(queue, std::vector<std::uint32_t>(K_ROUNDS * K_GROUPS, 0U)),
                          sums_(queue, std::vector<std::uint32_t>(K_ROUNDS * K_GROUPS, 0U))
                    {
                    }

                    /** @brief Returns whether the device holds K_GROUPS groups at once. */
                    [[nodiscard]] bool fits() const
                    {
                        return Launch::co_resident_groups<RoundsKernel>(queue_, K_ITEMS, 0) >=
                               K_GROUPS;
                    }

                    /** @brief Zeroes the arrays, runs every round once on K_GROUPS groups. */
                    void run()
                    {
                        std::fill(values_.get(), values_.get() + K_ROUNDS * K_GROUPS, 0U);
                        std::fill(sums_.get(), sums_.get() + K_ROUNDS * K_GROUPS, 0U);
                        std::uint32_t* counter = counter_.get();
                        std::uint32_t* values = values_.get();
                        std::uint32_t* sums = sums_.get();
                        Launch::submit_ticketed<RoundsKernel>(
                            queue_, Launch::TicketedLaunch{K_GROUPS, true}, K_ITEMS, {},
                            [&](sycl::handler&, std::uint32_t groups)
                            {
                                return RoundsKernel{counter, groups, values, sums};
                            }).wait_and_throw();
                    }

                    /** @brief Returns what group @p g summed in round @p r. */
                    [[nodiscard]] std::uint32_t sum(std::uint32_t r, std::uint32_t g) const
                    {
                        return sums_.get()[r * K_GROUPS + g];
                    }

                    /** @brief Returns the counter after a launch. */
                    [[nodiscard]] std::uint32_t counter() const
                    {
                        return counter_.get()[0];
                    }

                private:
                    sycl::queue& queue_;                ///< The queue the rounds run on.
                    SharedArray<std::uint32_t> counter_; ///< The arrival count.
                    SharedArray<std::uint32_t> values_;  ///< What each group wrote.
                    SharedArray<std::uint32_t> sums_;    ///< What each group summed.
            };

            /** @brief Returns the sum of round @p r's values, 4r + 1 to 4r + 4: 16r + 10. */
            [[nodiscard]] constexpr std::uint32_t round_sum(std::uint32_t r) noexcept
            {
                return 16U * r + 10U;
            }
        } // namespace

        TEST(Medium_GridBarrier, EveryGroupSumsEveryGroupsValueOfTheRound)
        {
            Rounds rounds(TestEnvironment::queue());
            if (!rounds.fits())
                GTEST_SKIP() << "the device does not hold " << K_GROUPS << " groups at once";

            rounds.run();

            EXPECT_EQ(rounds.sum(0, 0), round_sum(0));
            EXPECT_EQ(rounds.sum(K_ROUNDS / 2, 1), round_sum(K_ROUNDS / 2));
            EXPECT_EQ(rounds.sum(K_ROUNDS - 1, K_GROUPS - 1), round_sum(K_ROUNDS - 1));
        }

        TEST(Medium_GridBarrier, TheLastGroupLeavesTheCounterZero)
        {
            Rounds rounds(TestEnvironment::queue());
            if (!rounds.fits())
                GTEST_SKIP() << "the device does not hold " << K_GROUPS << " groups at once";

            rounds.run();

            EXPECT_EQ(rounds.counter(), 0U);
        }

        TEST(Medium_GridBarrier, ASecondLaunchOnTheSameCounterMeetsAgain)
        {
            Rounds rounds(TestEnvironment::queue());
            if (!rounds.fits())
                GTEST_SKIP() << "the device does not hold " << K_GROUPS << " groups at once";
            rounds.run();

            rounds.run();

            EXPECT_EQ(rounds.sum(K_ROUNDS - 1, 0), round_sum(K_ROUNDS - 1));
        }
    } // namespace Test
} // namespace SushiBLAS
