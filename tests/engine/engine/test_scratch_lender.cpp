/**************************************************************************/
/* test_scratch_lender.cpp                                                */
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
 * @file test_scratch_lender.cpp
 * @brief Tests that a lease a task body takes returns to the pool once its event completes.
 * @author Mustafa Garip
 */

#include <future>
#include <memory>
#include <thread>
#include <vector>
#include <cstddef>
#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/runtime_scratch_source.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/scratch_lending.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Leases from a pool it owns and keeps the size of every lease asked for. */
            class RecordingLending final : public ScratchLending
            {
                public:
                    /** @brief Builds a lending over its own host pool. */
                    RecordingLending() : pool_(source_)
                    {

                    }

                    /** @brief Records @p bytes and leases them from the host pool. */
                    [[nodiscard]] ScratchBuffer lease(std::size_t bytes,
                                                      const KernelPairDispatcher&) const override
                    {
                        asked_.push_back(bytes);
                        return ScratchBuffer(pool_, bytes, 0);
                    }

                    /** @brief Returns the sizes asked for, in order. */
                    [[nodiscard]] const std::vector<std::size_t>& asked() const noexcept
                    {
                        return asked_;
                    }

                private:
                    /// @brief The source of the pool.
                    HostScratchSource source_;

                    /// @brief The pool every lease comes from.
                    mutable ScratchPool pool_;

                    /// @brief The sizes asked for.
                    mutable std::vector<std::size_t> asked_;
            };

            /**
             * @brief Leases from @p lender, submits work that sets @p started and waits on @p gate to
             *        the lease's queue, and throws with the lease as the last handle.
             * @return The event of the gated work, through @p work.
             * @throws std::runtime_error always.
             */
            void lease_submit_and_throw(const ScratchLender& lender,
                                        const KernelPairDispatcher& dispatcher,
                                        const std::shared_future<void>& gate,
                                        std::promise<void>& started, sycl::event& work)
            {
                const ScratchBuffer lease = lender.lease(128, dispatcher);
                work = lease.storage()->queue().submit(
                    [&](sycl::handler& cgh)
                    {
                        cgh.host_task([gate, &started]
                        {
                            started.set_value();
                            gate.wait();
                        });
                    });
                throw std::runtime_error("The body failed after its first submit.");
            }

            /** @brief Returns whether @p event has completed. */
            [[nodiscard]] bool has_completed(const sycl::event& event)
            {
                return event.get_info<sycl::info::event::command_execution_status>() ==
                       sycl::info::event_command_status::complete;
            }
        } // namespace

        TEST(Small_ScratchLender, ALeaseGoesThroughTheLendingItWasGiven)
        {
            const auto lending = std::make_shared<const RecordingLending>();
            const ScratchLender lender(lending);
            const KernelPairDispatcher dispatcher(ExecutionMode::ForceReference);

            const ScratchBuffer lease = lender.lease(96, dispatcher);

            EXPECT_EQ(lending->asked(), std::vector<std::size_t>{96});
            EXPECT_EQ(lease.bytes(), std::size_t{96});
        }

        TEST(Small_ScratchLender, ANullLendingIsRefused)
        {
            EXPECT_THROW(ScratchLender(std::shared_ptr<const ScratchLending>()), std::runtime_error);
        }

        TEST(Small_ScratchLender, ALenderThatOutlivesItsPoolLendsNothingAndHoldsNoBlock)
        {
            HostScratchSource source;
            std::optional<ScratchPool> pool(std::in_place, source);
            const ScratchLender lender(*pool);
            const KernelPairDispatcher dispatcher(ExecutionMode::ForceReference);
            {
                const ScratchBuffer lease = lender.lease(64, dispatcher);
            }

            pool.reset();

            EXPECT_EQ(source.live_blocks(), std::size_t{0});
            EXPECT_THROW((void)lender.lease(64, dispatcher), std::runtime_error);
        }

        TEST(Medium_ScratchLender, ALeaseDroppedByAFailedBodyWaitsForTheWorkItSubmitted)
        {
            RuntimeScratchSource source(TestEnvironment::runtime());
            ScratchPool pool(source);
            const ScratchLender lender(pool);
            const KernelPairDispatcher dispatcher(ExecutionMode::Auto,
                                                  TestEnvironment::runtime().advanced().queue(
                                                      SushiRuntime::DeviceIndex{0}));
            std::promise<void> release;
            const std::shared_future<void> gate = release.get_future().share();
            std::promise<void> started;
            std::future<void> work_started = started.get_future();
            std::thread opener([&release, &work_started]
            {
                work_started.wait();
                release.set_value();
            });
            sycl::event work;

            EXPECT_THROW(lease_submit_and_throw(lender, dispatcher, gate, started, work),
                         std::runtime_error);
            const bool completed_on_return = has_completed(work);
            opener.join();

            EXPECT_TRUE(completed_on_return);
            EXPECT_EQ(pool.idle_block_count(), std::size_t{1});
        }

        TEST(Medium_ScratchLender, ThePoolsDeathWaitsForTheWorkOfAPendingBlock)
        {
            HostScratchSource source;
            std::optional<ScratchPool> pool(std::in_place, source);
            const ScratchLender lender(*pool);
            sycl::queue& queue = TestEnvironment::queue();
            const KernelPairDispatcher dispatcher(ExecutionMode::Auto, queue);
            std::promise<void> release;
            const std::shared_future<void> gate = release.get_future().share();
            std::promise<void> started;
            std::future<void> work_started = started.get_future();
            const sycl::event work = queue.submit(
                [&](sycl::handler& cgh)
                {
                    cgh.host_task([gate, &started]
                    {
                        started.set_value();
                        gate.wait();
                    });
                });
            {
                const ScratchBuffer scratch = lender.lease(128, dispatcher);
                scratch.return_after(work);
            }
            std::thread opener([&release, &work_started]
            {
                work_started.wait();
                release.set_value();
            });

            pool.reset();
            const bool completed_on_return = has_completed(work);
            opener.join();

            EXPECT_TRUE(completed_on_return);
            EXPECT_EQ(source.live_blocks(), std::size_t{0});
        }

        TEST(Medium_ScratchLender, ALeaseStaysPendingWhileAnEarlierEventOfItsWorkRuns)
        {
            HostScratchSource source;
            ScratchPool pool(source);
            const ScratchLender lender(pool);
            sycl::queue& queue = TestEnvironment::queue();
            const KernelPairDispatcher dispatcher(ExecutionMode::Auto, queue);
            std::promise<void> release;
            const std::shared_future<void> gate = release.get_future().share();
            sycl::event first = queue.submit(
                [&](sycl::handler& cgh) { cgh.host_task([gate] { gate.wait(); }); });
            {
                const ScratchBuffer scratch = lender.lease(128, dispatcher);
                scratch.return_after(std::vector<sycl::event>{first, sycl::event()});
            }
            const std::size_t pending_while_first_runs = pool.shelf()->pending_block_count();

            release.set_value();
            first.wait();

            EXPECT_EQ(pending_while_first_runs, std::size_t{1});
        }

        TEST(Medium_ScratchLender, ALeaseReturnsOnlyAfterTheEventOfItsWorkCompletes)
        {
            HostScratchSource source;
            ScratchPool pool(source);
            const ScratchLender lender(pool);
            sycl::queue& queue = TestEnvironment::queue();
            const KernelPairDispatcher dispatcher(ExecutionMode::Auto, queue);
            std::promise<void> release;
            std::shared_future<void> gate = release.get_future().share();
            sycl::event work = queue.submit(
                [&](sycl::handler& cgh) { cgh.host_task([gate] { gate.wait(); }); });
            {
                const ScratchBuffer scratch = lender.lease(128, dispatcher);
                scratch.return_after(work);
            }
            const std::size_t pending_while_running = pool.shelf()->pending_block_count();

            release.set_value();
            work.wait();
            pool.shelf()->reclaim_completed();

            EXPECT_EQ(pending_while_running, std::size_t{1});
            EXPECT_EQ(pool.shelf()->pending_block_count(), std::size_t{0});
            EXPECT_EQ(pool.idle_block_count(), std::size_t{1});
        }
    } // namespace Test
} // namespace SushiBLAS
