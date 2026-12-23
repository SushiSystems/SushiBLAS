/**************************************************************************/
/* test_scratch_shelf.cpp                                                 */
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
 * @file test_scratch_shelf.cpp
 * @brief Tests the shelf of idle device scratch blocks and its size classes.
 * @author Mustafa Garip
 */

#include <future>
#include <memory>
#include <string>
#include <thread>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/tensor/storage.hpp>

#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "support/scripted_work_watcher.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Names a request and the size class it must be rounded up to. */
            struct ClassRow
            {
                const char* name;      /**< The row name a failure shows. */
                std::size_t request;   /**< The bytes asked for. */
                std::size_t expected;  /**< The bytes of the class that serves it. */
            };

            /** @brief Returns requests at and past the class edges, each with its fold counter cell. */
            std::vector<ClassRow> class_rows()
            {
                return {{"OneByte", 1, 128},
                        {"TheSmallestClassLessItsCounterCell", 124, 128},
                        {"OneByteOverTheSmallestClassLessItsCounterCell", 125, 256},
                        {"TheLargestClassLessItsCounterCell", 4092, 4096}};
            }

            /**
             * @brief Leases a block from @p shelf, writes @p value into its fold counter cell and
             *        throws while the lease is the last handle on it.
             * @throws std::runtime_error always.
             */
            void lease_and_throw(const SushiRuntime::sushi_ptr<SushiBLAS::Detail::ScratchShelf>& shelf,
                                 std::uint32_t value)
            {
                const ScratchBuffer lease(shelf, 64, 0);
                *lease.fold_counter() = value;
                throw std::runtime_error("The body failed after its lease.");
            }

            /** @brief Names whether an idle block waits before the lease and what the counters read after. */
            struct HitRow
            {
                const char* name;     /**< The row name a failure shows. */
                bool idle_first;      /**< Whether a block of the class is returned before the lease. */
                std::uint64_t hits;   /**< The pool hits after the lease. */
            };

            /** @brief Returns the lease that finds its class empty and the one that finds an idle block. */
            std::vector<HitRow> hit_rows()
            {
                return {{"ALeaseThatFindsItsClassEmptyIsAMiss", false, 0},
                        {"ALeaseAnIdleBlockAnswersIsAHit", true, 1}};
            }
        } // namespace

        /** @brief Builds one empty shelf over a host source for each test. */
        class Small_ScratchShelf : public ::testing::Test
        {
            protected:
                /** @brief Takes count blocks of bytes bytes each from the shelf. */
                std::vector<SushiBLAS::Detail::ScratchBlock*> take_blocks(std::size_t count,
                                                                         std::size_t bytes)
                {
                    std::vector<SushiBLAS::Detail::ScratchBlock*> blocks;
                    blocks.reserve(count);
                    for (std::size_t index = 0; index < count; ++index)
                        blocks.push_back(shelf_->take(bytes, 0));
                    return blocks;
                }

                /** @brief Gives every block back to the shelf. */
                void give_back_all(const std::vector<SushiBLAS::Detail::ScratchBlock*>& blocks)
                {
                    for (SushiBLAS::Detail::ScratchBlock* block : blocks)
                        shelf_->give_back(block);
                }

                /// @brief The source that serves every block of the shelf.
                HostScratchSource source_;

                /// @brief The shelf under test; empty when a test starts.
                SushiRuntime::sushi_ptr<SushiBLAS::Detail::ScratchShelf> shelf_ =
                    SushiRuntime::make_sushi<SushiBLAS::Detail::ScratchShelf>(source_);
        };

        /** @brief Runs one row of class_rows() on an empty shelf. */
        class Small_ScratchShelfClass : public Small_ScratchShelf,
                                        public ::testing::WithParamInterface<ClassRow>
        {

        };

        TEST_P(Small_ScratchShelfClass, ARequestIsRoundedUpToItsClass)
        {
            SushiBLAS::Detail::ScratchBlock* block = shelf_->take(GetParam().request, 0);
            ASSERT_NE(block, nullptr);

            EXPECT_EQ(SushiBLAS::Detail::scratch_class_bytes(block->size_class),
                      GetParam().expected);
            shelf_->give_back(block);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_ScratchShelfClass, ::testing::ValuesIn(class_rows()),
            [](const ::testing::TestParamInfo<ClassRow>& info)
            { return std::string(info.param.name); });

        TEST_F(Small_ScratchShelf, AReturnedBlockIsLentAgain)
        {
            SushiBLAS::Detail::ScratchBlock* first = shelf_->take(128, 0);
            const void* first_base = first->storage->allocation_base();
            shelf_->give_back(first);
            const std::size_t served_after_return = source_.served_blocks();

            SushiBLAS::Detail::ScratchBlock* second = shelf_->take(128, 0);

            EXPECT_EQ(second->storage->allocation_base(), first_base);
            EXPECT_EQ(source_.served_blocks(), served_after_return);
            shelf_->give_back(second);
        }

        TEST_F(Small_ScratchShelf, ABlockAboveTheLargestClassIsKeptIdleAndLentAgain)
        {
            SushiBLAS::Detail::ScratchBlock* block = shelf_->take(4097, 0);
            EXPECT_EQ(block->size_class, SushiBLAS::Detail::K_SCRATCH_UNPOOLED);
            shelf_->give_back(block);
            ASSERT_EQ(shelf_->idle_block_count(), std::size_t{1});

            SushiBLAS::Detail::ScratchBlock* again = shelf_->take(4097, 0);

            EXPECT_EQ(source_.served_blocks(), std::size_t{1});
            EXPECT_EQ(shelf_->pool_hits(), std::uint64_t{1});
            shelf_->give_back(again);
        }

        TEST_F(Small_ScratchShelf, ABlockAboveTheCeilingOfIdleBytesIsFreedWhenGivenBack)
        {
            SushiBLAS::Detail::ScratchBlock* block =
                shelf_->take(SushiBLAS::Detail::K_SCRATCH_LARGE_IDLE_BYTES + 1, 0);

            shelf_->give_back(block);

            EXPECT_EQ(shelf_->idle_block_count(), std::size_t{0});
            EXPECT_EQ(source_.live_blocks(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelf, TrimFreesAnIdleBlockAboveTheLargestClass)
        {
            shelf_->give_back(shelf_->take(8192, 0));
            ASSERT_EQ(source_.live_blocks(), std::size_t{1});

            shelf_->trim();

            EXPECT_EQ(shelf_->idle_block_count(), std::size_t{0});
            EXPECT_EQ(source_.live_blocks(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelf, AFullClassFreesWhatItCannotKeep)
        {
            const std::size_t taken = SushiBLAS::Detail::K_SCRATCH_IDLE_BLOCKS_PER_CLASS + 1;

            give_back_all(take_blocks(taken, 512));

            EXPECT_EQ(shelf_->idle_block_count(),
                      SushiBLAS::Detail::K_SCRATCH_IDLE_BLOCKS_PER_CLASS);
            EXPECT_EQ(source_.served_blocks(), taken);
            EXPECT_EQ(source_.live_blocks(), SushiBLAS::Detail::K_SCRATCH_IDLE_BLOCKS_PER_CLASS);
        }

        TEST_F(Small_ScratchShelf, TrimFreesEveryIdleBlock)
        {
            SushiBLAS::Detail::ScratchBlock* narrow = shelf_->take(128, 0);
            SushiBLAS::Detail::ScratchBlock* wide = shelf_->take(4096, 0);
            shelf_->give_back(narrow);
            shelf_->give_back(wide);
            ASSERT_EQ(shelf_->idle_block_count(), std::size_t{2});
            ASSERT_EQ(source_.live_blocks(), std::size_t{2});

            shelf_->trim();

            EXPECT_EQ(shelf_->idle_block_count(), std::size_t{0});
            EXPECT_EQ(source_.live_blocks(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelf, AnUnknownDeviceIsRefusedBeforeAnyAllocation)
        {
            EXPECT_THROW((void)shelf_->take(128, source_.device_count()), std::runtime_error);
            EXPECT_EQ(source_.served_blocks(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelf, ANewBlockHandsOutAZeroFoldCounter)
        {
            SushiBLAS::Detail::ScratchBlock* block = shelf_->take(64, 0);

            EXPECT_EQ(*block->fold_counter(), std::uint32_t{0});
            shelf_->give_back(block);
        }

        TEST_F(Small_ScratchShelf, TheFoldCounterIsTheLastWordOfTheBlockAfterTheLentBytes)
        {
            SushiBLAS::Detail::ScratchBlock* block = shelf_->take(124, 0);
            const auto* base = static_cast<const std::byte*>(block->storage->allocation_base());

            EXPECT_EQ(reinterpret_cast<const std::byte*>(block->fold_counter()), base + 124);
            shelf_->give_back(block);
        }

        TEST_F(Small_ScratchShelf, ALeaseDroppedWhileAnExceptionIsInFlightComesBackWithAZeroFoldCounter)
        {
            EXPECT_THROW(lease_and_throw(shelf_, 7), std::runtime_error);

            const ScratchBuffer again(shelf_, 64, 0);

            EXPECT_EQ(source_.served_blocks(), std::size_t{1});
            EXPECT_EQ(*again.fold_counter(), std::uint32_t{0});
        }

        TEST_F(Small_ScratchShelf, AClosedShelfRefusesALease)
        {
            shelf_->close();

            EXPECT_THROW((void)shelf_->take(64, 0), std::runtime_error);
            EXPECT_EQ(source_.served_blocks(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelf, ClosingFreesEveryIdleBlock)
        {
            shelf_->give_back(shelf_->take(64, 0));
            shelf_->give_back(shelf_->take(8192, 0));

            shelf_->close();

            EXPECT_EQ(shelf_->idle_block_count(), std::size_t{0});
            EXPECT_EQ(source_.live_blocks(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelf, ABlockReturnedToAClosedShelfIsFreed)
        {
            SushiBLAS::Detail::ScratchBlock* lent = shelf_->take(64, 0);
            shelf_->close();

            shelf_->give_back(lent);

            EXPECT_EQ(source_.live_blocks(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelf, ALeaseAboveTheLargestClassThatAllocatesIsCountedAsUnpooled)
        {
            const std::size_t above = SushiBLAS::Detail::K_SCRATCH_MAX_BLOCK_BYTES + 1;
            SushiBLAS::Detail::ScratchBlock* big = shelf_->take(above, 0);
            SushiBLAS::Detail::ScratchBlock* second = shelf_->take(above, 0);

            EXPECT_EQ(shelf_->unpooled_leases(), std::uint64_t{2});
            EXPECT_EQ(shelf_->pool_misses(), std::uint64_t{0});
            shelf_->give_back(big);
            shelf_->give_back(second);
        }

        /** @brief Runs one row of hit_rows() on an empty shelf. */
        class Small_ScratchShelfLease : public Small_ScratchShelf,
                                        public ::testing::WithParamInterface<HitRow>
        {
            protected:
                /** @brief Leaves one idle block of the smallest class on the shelf when asked to. */
                void return_an_idle_block_when(bool idle)
                {
                    if (idle)
                        shelf_->give_back(shelf_->take(128, 0));
                }
        };

        TEST_P(Small_ScratchShelfLease, CountsAHitOrAMissByWhetherItsClassHoldsAnIdleBlock)
        {
            return_an_idle_block_when(GetParam().idle_first);

            SushiBLAS::Detail::ScratchBlock* lease = shelf_->take(128, 0);

            EXPECT_EQ(shelf_->pool_misses(), std::uint64_t{1});
            EXPECT_EQ(shelf_->pool_hits(), GetParam().hits);
            shelf_->give_back(lease);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_ScratchShelfLease, ::testing::ValuesIn(hit_rows()),
            [](const ::testing::TestParamInfo<HitRow>& info)
            { return std::string(info.param.name); });
        /** @brief Holds a host source and a shelf whose waits a test gates. */
        class ScratchShelfRecovery : public ::testing::Test
        {
            protected:
                /// @brief Serves the blocks; a host block has no queue.
                HostScratchSource source_;

                /// @brief Answers every query as Running and blocks every wait on gate_.
                std::shared_ptr<ScriptedWorkWatcher> watcher_ =
                    std::make_shared<ScriptedWorkWatcher>(ScriptedAnswer::Running);

                /// @brief The shelf under test, reading work through watcher_.
                SushiRuntime::sushi_ptr<SushiBLAS::Detail::ScratchShelf> shelf_ =
                    SushiRuntime::make_sushi<SushiBLAS::Detail::ScratchShelf>(source_, watcher_);
        };

        /** @brief Runs the recovery tests on one thread. */
        using Small_ScratchShelfRecovery = ScratchShelfRecovery;

        /** @brief Runs the recovery tests that start a second thread. */
        using Medium_ScratchShelfRecovery = ScratchShelfRecovery;

        TEST_F(Medium_ScratchShelfRecovery, ALeaseOfAnotherClassIsServedWhileAFailedBlockRecovers)
        {
            std::promise<void> gate;
            watcher_->hold_waits(gate.get_future().share());
            SushiBLAS::Detail::ScratchBlock* failed = shelf_->take(64, 0);

            std::thread recovering([&] { shelf_->give_back_lent(failed, true); });
            while (watcher_->waits_entered() == 0)
                std::this_thread::yield();

            SushiBLAS::Detail::ScratchBlock* other = shelf_->take(1024, 0);
            EXPECT_NE(other, nullptr);
            shelf_->give_back(other);

            gate.set_value();
            recovering.join();
            EXPECT_EQ(shelf_->idle_block_count(), std::size_t{2});
        }

        /** @brief Holds a shelf whose work never ends unless told, and queues of one device. */
        class Medium_ScratchShelfQueueOrder : public ScratchShelfRecovery
        {
            protected:
                /** @brief Leases a block on @p queue, notes one event on it and returns it. */
                const void* return_with_running_work(const sycl::queue& queue)
                {
                    SushiBLAS::Detail::ScratchBlock* block = shelf_->take(64, 0, &queue);
                    const void* base = block->storage->allocation_base();
                    shelf_->note_work(block, std::vector<sycl::event>(1));
                    shelf_->give_back_lent(block, false);
                    return base;
                }

                /** @brief Returns the base of a block leased on @p queue, then gives it back. */
                const void* lease_base(const sycl::queue& queue)
                {
                    SushiBLAS::Detail::ScratchBlock* block = shelf_->take(64, 0, &queue);
                    const void* base = block->storage->allocation_base();
                    shelf_->give_back(block);
                    return base;
                }

                /// @brief An in-order queue the blocks are returned on.
                sycl::queue first_ = sycl::queue(TestEnvironment::queue().get_device(),
                                                 sycl::property::queue::in_order());

                /// @brief A second in-order queue of the same device.
                sycl::queue second_ = sycl::queue(TestEnvironment::queue().get_device(),
                                                  sycl::property::queue::in_order());

                /// @brief An out-of-order queue of the same device.
                sycl::queue unordered_ = sycl::queue(TestEnvironment::queue().get_device());
        };

        TEST_F(Medium_ScratchShelfQueueOrder, ABlockServesTheNextLeaseOfItsQueueWithoutAQuery)
        {
            const void* returned = return_with_running_work(first_);

            EXPECT_EQ(lease_base(first_), returned);
            EXPECT_EQ(watcher_->queries_asked(), std::size_t{0});
        }

        TEST_F(Medium_ScratchShelfQueueOrder, ALeaseOnAnotherQueueAllocatesWhileTheWorkRuns)
        {
            const void* returned = return_with_running_work(first_);

            EXPECT_NE(lease_base(second_), returned);
            EXPECT_EQ(source_.served_blocks(), std::size_t{2});
        }

        TEST_F(Medium_ScratchShelfQueueOrder, ALeaseOnAnotherQueueTakesTheBlockOnceItsWorkEnded)
        {
            const void* returned = return_with_running_work(first_);
            watcher_->answer(ScriptedAnswer::Complete);

            EXPECT_EQ(lease_base(second_), returned);
        }

        TEST_F(Medium_ScratchShelfQueueOrder, AnOutOfOrderQueueReturnsThroughTheQuery)
        {
            static_cast<void>(return_with_running_work(unordered_));

            EXPECT_EQ(shelf_->pending_block_count(), std::size_t{1});
        }

        TEST_F(Medium_ScratchShelfQueueOrder, TrimHoldsABlockWhoseWorkRunsPending)
        {
            static_cast<void>(return_with_running_work(first_));

            shelf_->trim();

            EXPECT_EQ(shelf_->pending_block_count(), std::size_t{1});
            EXPECT_EQ(shelf_->idle_block_count(), std::size_t{0});
        }

        TEST_F(Small_ScratchShelfRecovery, AFailedHostBlockWaitsOnItsNotedWorkAndComesBackZeroed)
        {
            SushiBLAS::Detail::ScratchBlock* block = shelf_->take(64, 0);
            *block->fold_counter() = 9;
            shelf_->note_work(block, std::vector<sycl::event>(1));

            shelf_->give_back_lent(block, true);

            EXPECT_EQ(watcher_->waits_entered(), std::size_t{1});
            SushiBLAS::Detail::ScratchBlock* again = shelf_->take(64, 0);
            EXPECT_EQ(*again->fold_counter(), std::uint32_t{0});
            shelf_->give_back(again);
        }
    } // namespace Test
} // namespace SushiBLAS
