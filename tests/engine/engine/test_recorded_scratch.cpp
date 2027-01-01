/**************************************************************************/
/* test_recorded_scratch.cpp                                              */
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
 * @file test_recorded_scratch.cpp
 * @brief Tests that the recordings of one body share their blocks and give them back at its end.
 * @author Mustafa Garip
 */

#include <memory>
#include <new>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/recorded_scratch.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_recorded_hold.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>

#include "support/capped_scratch_source.hpp"
#include "support/scripted_work_watcher.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Records one body over a shelf whose watcher says that all work still runs. */
        class Small_RecordedScratch : public ::testing::Test
        {
            protected:
                /** @brief Leases @p bytes in the current recording. */
                [[nodiscard]] ScratchBuffer lease(std::size_t bytes)
                {
                    const auto make = [this, bytes]
                    {
                        return ScratchBuffer::for_recording(shelf_, bytes, 0);
                    };
                    return recorded_->lease(bytes, 0, make);
                }

                /// @brief The source that serves every block of the shelf.
                HostScratchSource source_;

                /// @brief Refuses the blocks no test needs, so none allocates at the ceiling.
                CappedScratchSource capped_{source_, std::size_t{4096}};

                /// @brief The shelf the blocks come from; empty when a test starts.
                SushiRuntime::sushi_ptr<SushiBLAS::Detail::ScratchShelf> shelf_ =
                    SushiRuntime::make_sushi<SushiBLAS::Detail::ScratchShelf>(
                        capped_,
                        std::make_shared<const ScriptedWorkWatcher>(ScriptedAnswer::Running));

                /// @brief The scratch under test; a test ends its life by resetting it.
                std::optional<SushiBLAS::Detail::RecordedScratch> recorded_{std::in_place};
        };

        TEST_F(Small_RecordedScratch, ALaterRecordingIsLentTheBlocksOfTheFirst)
        {
            recorded_->begin_recording();
            const void* const small = lease(64).data();
            const void* const large = lease(640).data();

            recorded_->begin_recording();

            EXPECT_EQ(lease(64).data(), small);
            EXPECT_EQ(lease(640).data(), large);
            EXPECT_EQ(source_.live_blocks(), std::size_t{2});
        }

        TEST_F(Small_RecordedScratch, TwoLeasesOfOneRecordingAreTwoBlocks)
        {
            recorded_->begin_recording();

            const ScratchBuffer first = lease(64);
            const ScratchBuffer second = lease(64);

            EXPECT_NE(first.data(), second.data());
        }

        TEST_F(Small_RecordedScratch, ABlockStaysLentAfterTheBodyDropsItsLease)
        {
            recorded_->begin_recording();
            const void* const kept = lease(64).data();

            const ScratchBuffer other(shelf_, 64, 0);

            EXPECT_NE(other.data(), kept);
        }

        TEST_F(Small_RecordedScratch, ItsEndGivesTheBlocksBackWithoutAskingTheRecordedEvents)
        {
            recorded_->begin_recording();
            lease(64).return_after(std::vector<sycl::event>{sycl::event()});

            recorded_.reset();

            EXPECT_EQ(shelf_->idle_block_count(), std::size_t{1});
            EXPECT_EQ(shelf_->pending_block_count(), std::size_t{0});
        }

        TEST_F(Small_RecordedScratch, RegressionACounterCellAReplayLeftSetIsZeroAtTheNextLease)
        {
            recorded_->begin_recording();
            *lease(64).fold_counter() = 7;

            recorded_.reset();

            EXPECT_EQ(*ScratchBuffer(shelf_, 64, 0).fold_counter(), std::uint32_t{0});
            EXPECT_EQ(source_.served_blocks(), std::size_t{1}) << "the lease took the same block";
        }

        TEST_F(Small_RecordedScratch, ALeaseThatPassesTheCeilingOfTheDeviceIsRefused)
        {
            recorded_->begin_recording();

            EXPECT_THROW((void)lease(SushiBLAS::Detail::K_SCRATCH_RECORDED_BYTES + 1),
                         std::runtime_error);
            EXPECT_EQ(source_.served_blocks(), std::size_t{0});
        }

        TEST_F(Small_RecordedScratch, BytesThatCameBackMakeRoomUnderTheCeiling)
        {
            constexpr std::size_t K_CEILING = SushiBLAS::Detail::K_SCRATCH_RECORDED_BYTES;
            recorded_->begin_recording();
            (void)lease(64);
            EXPECT_THROW((void)lease(K_CEILING), std::runtime_error);

            recorded_.emplace();

            EXPECT_THROW((void)lease(K_CEILING), std::bad_alloc)
                << "the ceiling lets the lease through to the source, which has no such block";
        }
    } // namespace Test
} // namespace SushiBLAS
