/**************************************************************************/
/* test_scratch_pending_returns.cpp                                       */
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
 * @file test_scratch_pending_returns.cpp
 * @brief Tests that ScratchPendingReturns holds, recovers and drains returned scratch blocks.
 * @author Mustafa Garip
 */

#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/scratch_block.hpp>
#include <SushiBLAS/engine/scratch_pending_returns.hpp>

#include "support/scripted_work_watcher.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds a host source, a scripted watcher and the returns under test. */
        class Small_ScratchPendingReturns : public ::testing::Test
        {
            protected:
                /** @brief Serves one 128-byte block whose fold counter cell reads @p counter. */
                std::unique_ptr<SushiBLAS::Detail::ScratchBlock> block_with_counter(
                    std::uint32_t counter)
                {
                    auto block = std::make_unique<SushiBLAS::Detail::ScratchBlock>();
                    block->storage = source.serve(128, 0);
                    block->capacity = 128;
                    *block->fold_counter() = counter;
                    return block;
                }

                /// @brief Serves the blocks and counts the live ones.
                HostScratchSource source;

                /// @brief Answers every query as a test tells it.
                std::shared_ptr<ScriptedWorkWatcher> watcher =
                    std::make_shared<ScriptedWorkWatcher>(ScriptedAnswer::Running);

                /// @brief The returns under test.
                SushiBLAS::Detail::ScratchPendingReturns returns{watcher};
        };

        TEST_F(Small_ScratchPendingReturns, ABlockWhoseWorkRunsStaysHeld)
        {
            std::unique_ptr<SushiBLAS::Detail::ScratchBlock> block = block_with_counter(0);
            std::vector<sycl::event> work(1);
            ASSERT_TRUE(returns.hold(block, work));

            EXPECT_TRUE(returns.take_ended().empty());
            EXPECT_EQ(returns.count(), std::size_t{1});
        }

        TEST_F(Small_ScratchPendingReturns, ABlockWhoseWorkEndedIsTakenOut)
        {
            std::unique_ptr<SushiBLAS::Detail::ScratchBlock> block = block_with_counter(0);
            std::vector<sycl::event> work(1);
            ASSERT_TRUE(returns.hold(block, work));
            watcher->answer(ScriptedAnswer::Complete);

            EXPECT_EQ(returns.take_ended().size(), std::size_t{1});
            EXPECT_EQ(returns.count(), std::size_t{0});
        }

        TEST_F(Small_ScratchPendingReturns, ABlockWhoseWorkFailedComesOutWaitedOnAndWithAZeroCounter)
        {
            std::unique_ptr<SushiBLAS::Detail::ScratchBlock> block = block_with_counter(7);
            std::vector<sycl::event> work(1);
            ASSERT_TRUE(returns.hold(block, work));
            watcher->answer(ScriptedAnswer::Throws);

            std::vector<std::unique_ptr<SushiBLAS::Detail::ScratchBlock>> ended =
                returns.take_ended();

            ASSERT_EQ(ended.size(), std::size_t{1});
            EXPECT_EQ(*ended[0]->fold_counter(), std::uint32_t{0});
            EXPECT_EQ(watcher->waits_entered(), std::size_t{1});
        }

        TEST_F(Small_ScratchPendingReturns, DrainWaitsOnEveryHeldBlockAndFreesIt)
        {
            std::unique_ptr<SushiBLAS::Detail::ScratchBlock> block = block_with_counter(0);
            std::vector<sycl::event> work(1);
            ASSERT_TRUE(returns.hold(block, work));

            returns.drain();

            EXPECT_EQ(watcher->waits_entered(), std::size_t{1});
            EXPECT_EQ(source.live_blocks(), std::size_t{0});
        }

        TEST(Small_ScratchPendingReturnsBuild, ANullWatcherIsRefused)
        {
            EXPECT_THROW(SushiBLAS::Detail::ScratchPendingReturns(nullptr), std::runtime_error);
        }
    } // namespace Test
} // namespace SushiBLAS
