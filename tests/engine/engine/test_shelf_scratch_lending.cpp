/**************************************************************************/
/* test_shelf_scratch_lending.cpp                                         */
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
 * @file test_shelf_scratch_lending.cpp
 * @brief Tests that ShelfScratchLending leases from its pool's shelf and keeps the lease of a body
 *        that is being recorded.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/recorded_scratch.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/shelf_scratch_lending.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Builds a lending over an empty host pool for each test. */
        class ShelfScratchLendingTest : public ::testing::Test
        {
            protected:
                /// @brief Serves the pool's blocks from host memory.
                HostScratchSource source;

                /// @brief The pool the lending leases from.
                ScratchPool pool{source};

                /// @brief The lending under test.
                const ShelfScratchLending lending{pool};

                /// @brief A dispatcher with no queue, as a host engine's is.
                const KernelPairDispatcher dispatcher{ExecutionMode::ForceReference};
        };

        /** @brief Leases with no queue. */
        using Small_ShelfScratchLending = ShelfScratchLendingTest;

        /** @brief Leases on a device's queue. */
        using Medium_ShelfScratchLending = ShelfScratchLendingTest;

        TEST_F(Small_ShelfScratchLending, AZeroByteLeaseTakesNoBlock)
        {
            const ScratchBuffer lease = lending.lease(0, dispatcher);

            EXPECT_TRUE(lease.is_empty());
            EXPECT_EQ(source.served_blocks(), std::size_t{0});
        }

        TEST_F(Small_ShelfScratchLending, ALeaseTakesItsBlockFromThePoolsShelf)
        {
            {
                const ScratchBuffer lease = lending.lease(64, dispatcher);
            }

            EXPECT_EQ(pool.idle_block_count(), std::size_t{1});
        }

        TEST_F(Medium_ShelfScratchLending, TheLeaseOfARecordedBodyStaysWithItsTask)
        {
            SushiBLAS::Detail::RecordedScratch recorded;
            const KernelPairDispatcher recording{ExecutionMode::ForceSYCL,
                                                 TestEnvironment::queue(), recorded};

            {
                const ScratchBuffer lease = lending.lease(64, recording);
            }

            EXPECT_EQ(recorded.block_count(), std::size_t{1});
            EXPECT_EQ(pool.idle_block_count(), std::size_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS
