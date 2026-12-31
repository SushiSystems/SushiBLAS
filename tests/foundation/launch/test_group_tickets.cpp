/**************************************************************************/
/* test_group_tickets.cpp                                                 */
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
 * @file test_group_tickets.cpp
 * @brief Tests that work-groups chained by GroupTickets see the work of smaller tickets, and that a
 *        queue that records refuses a launch of resident groups.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/ticketed_launch.hpp>

#include "support/recorded_queue_test.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds the work-items of one group of the chain. */
            inline constexpr std::size_t K_ITEMS = 64;

            /** @brief Holds the tickets of one chain launch. */
            inline constexpr std::uint32_t K_TICKETS = 200;

            /** @brief Makes the group of each ticket write one more than the ticket before it. */
            struct ChainKernel
            {
                Launch::GroupTickets tickets; /**< The counter, the done count and the flags. */
                std::uint32_t count;          /**< Tickets of the launch. */
                std::uint32_t* values;        /**< values[t] is written by the group of ticket t. */

                /** @brief Draws tickets until none is left, each one after the one before it. */
                void operator()(sycl::nd_item<1> item) const
                {
                    const sycl::group<1> group = item.get_group();
                    for (std::uint32_t t = tickets.draw(group); t < count; t = tickets.draw(group))
                    {
                        std::uint32_t before = 0;
                        if (t > 0)
                        {
                            tickets.wait(group, t - 1);
                            before = values[t - 1];
                        }
                        if (group.leader())
                            values[t] = before + 1;
                        tickets.publish(group, t);
                    }
                    tickets.finish(group);
                }
            };

            /** @brief Makes one group record whether a flag is ready before and after it is set. */
            struct ReadyKernel
            {
                Launch::GroupTickets tickets; /**< The counter, the done count and the flags. */
                std::uint32_t* seen;          /**< What is_ready gave before, then after. */

                /** @brief Asks for flag 0, sets it and asks again. */
                void operator()(sycl::nd_item<1> item) const
                {
                    const sycl::group<1> group = item.get_group();
                    for (std::uint32_t t = tickets.draw(group); t < 1; t = tickets.draw(group))
                    {
                        const bool before = tickets.is_ready(group, t);
                        tickets.publish(group, t);
                        const bool after = tickets.is_ready(group, t);
                        if (group.leader())
                        {
                            seen[0] = before ? 1U : 0U;
                            seen[1] = after ? 1U : 0U;
                        }
                    }
                    tickets.finish(group);
                }
            };

            /** @brief Holds the cells and the values of one chain. */
            class Chain
            {
                public:
                    /** @brief Allocates zeroed cells and values on the device of @p queue. */
                    explicit Chain(sycl::queue& queue)
                        : queue_(queue),
                          counter_(queue, std::vector<std::uint32_t>(1, 0U)),
                          cells_(queue, std::vector<std::uint32_t>(K_TICKETS + 1, 0U)),
                          values_(queue, std::vector<std::uint32_t>(K_TICKETS, 0U))
                    {

                    }

                    /** @brief Returns how the device runs the chain; no groups when it cannot. */
                    [[nodiscard]] Launch::TicketedLaunch plan() const
                    {
                        return Launch::plan_ticketed_launch(
                            Device::profile_for(queue_), K_TICKETS, [this]
                            {
                                return Launch::co_resident_groups<ChainKernel>(queue_, K_ITEMS, 0);
                            });
                    }

                    /** @brief Zeroes the values, runs the chain once and waits for it. */
                    void run(const Launch::TicketedLaunch& launch)
                    {
                        std::fill(values_.get(), values_.get() + K_TICKETS, 0U);
                        std::uint32_t* counter = counter_.get();
                        std::uint32_t* cells = cells_.get();
                        std::uint32_t* values = values_.get();
                        Launch::submit_ticketed<ChainKernel>(
                            queue_, launch, K_ITEMS, {},
                            [&](sycl::handler&, std::uint32_t groups)
                            {
                                return ChainKernel{
                                    Launch::GroupTickets(counter, cells, K_TICKETS, groups),
                                    K_TICKETS, values};
                            }).wait_and_throw();
                    }

                    /** @brief Returns the value ticket @p t wrote. */
                    [[nodiscard]] std::uint32_t value(std::uint32_t t) const
                    {
                        return values_.get()[t];
                    }

                    /** @brief Returns how many cells, the counter included, are not zero. */
                    [[nodiscard]] std::size_t nonzero_cells() const
                    {
                        std::size_t nonzero = counter_.get()[0] != 0U ? 1 : 0;
                        for (std::uint32_t c = 0; c <= K_TICKETS; ++c)
                            nonzero += cells_.get()[c] != 0U ? 1 : 0;
                        return nonzero;
                    }

                private:
                    sycl::queue& queue_;                   ///< The queue the chain runs on.
                    SharedArray<std::uint32_t> counter_;   ///< The cell that is zero at a start.
                    SharedArray<std::uint32_t> cells_;     ///< The done count and the flags.
                    SharedArray<std::uint32_t> values_;    ///< What each ticket wrote.
            };
        } // namespace

        TEST(Medium_GroupTickets, EachTicketWritesOneMoreThanTheTicketBeforeIt)
        {
            Chain chain(TestEnvironment::queue());
            const Launch::TicketedLaunch launch = chain.plan();
            if (launch.groups == 0)
                GTEST_SKIP() << "the device neither promises progress nor counts resident groups";

            chain.run(launch);

            EXPECT_EQ(chain.value(0), 1U);
            EXPECT_EQ(chain.value(K_TICKETS / 2), K_TICKETS / 2 + 1);
            EXPECT_EQ(chain.value(K_TICKETS - 1), K_TICKETS);
        }

        TEST(Medium_GroupTickets, TheLastGroupLeavesEveryCellZero)
        {
            Chain chain(TestEnvironment::queue());
            const Launch::TicketedLaunch launch = chain.plan();
            if (launch.groups == 0)
                GTEST_SKIP() << "the device neither promises progress nor counts resident groups";

            chain.run(launch);

            EXPECT_EQ(chain.nonzero_cells(), 0U);
        }

        TEST(Medium_GroupTickets, ASecondLaunchOnTheSameCellsDrawsFromTicketZero)
        {
            Chain chain(TestEnvironment::queue());
            const Launch::TicketedLaunch launch = chain.plan();
            if (launch.groups == 0)
                GTEST_SKIP() << "the device neither promises progress nor counts resident groups";
            chain.run(launch);

            chain.run(launch);

            EXPECT_EQ(chain.value(0), 1U);
            EXPECT_EQ(chain.value(K_TICKETS - 1), K_TICKETS);
        }

        TEST(Medium_GroupTickets, AFlagIsReadyOnlyOnceItIsPublished)
        {
            sycl::queue& queue = TestEnvironment::queue();
            SharedArray<std::uint32_t> counter(queue, std::vector<std::uint32_t>(1, 0U));
            SharedArray<std::uint32_t> cells(queue, std::vector<std::uint32_t>(2, 0U));
            SharedArray<std::uint32_t> seen(queue, std::vector<std::uint32_t>(2, 7U));
            const Launch::GroupTickets tickets(counter.get(), cells.get(), 1U, 1U);
            const ReadyKernel kernel{tickets, seen.get()};

            queue.submit([&](sycl::handler& h)
            {
                h.parallel_for(sycl::nd_range<1>{K_ITEMS, K_ITEMS}, kernel);
            }).wait_and_throw();

            EXPECT_EQ(seen.values(), (std::vector<std::uint32_t>{0U, 1U}));
        }

        /** @brief Records the launches of a test into a command graph. */
        using Medium_GroupTicketsRecorded = RecordedQueueTest;

        TEST_F(Medium_GroupTicketsRecorded, ALaunchOfResidentGroupsIsRefused)
        {
            Chain chain(queue_);

            EXPECT_THROW(chain.run(Launch::TicketedLaunch{1, true}), std::runtime_error);
        }
    } // namespace Test
} // namespace SushiBLAS
