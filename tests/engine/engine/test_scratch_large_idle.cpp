/**************************************************************************/
/* test_scratch_large_idle.cpp                                            */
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
 * @file test_scratch_large_idle.cpp
 * @brief Tests the idle scratch blocks above the size classes and their ceiling of bytes.
 * @author Mustafa Garip
 */

#include <memory>
#include <vector>
#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/scratch_block.hpp>
#include <SushiBLAS/engine/scratch_large_idle.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a block that holds capacity bytes and no allocation. */
            std::unique_ptr<SushiBLAS::Detail::ScratchBlock> block_of(std::size_t capacity)
            {
                auto block = std::make_unique<SushiBLAS::Detail::ScratchBlock>();
                block->capacity = capacity;
                return block;
            }
        } // namespace

        TEST(Small_ScratchLargeIdle, AKeptBlockIsLentToARequestItHolds)
        {
            SushiBLAS::Detail::ScratchLargeIdle idle;
            ASSERT_EQ(idle.keep(block_of(1000)), nullptr);

            const std::unique_ptr<SushiBLAS::Detail::ScratchBlock> lent = idle.take(900);

            ASSERT_NE(lent, nullptr);
            EXPECT_EQ(lent->capacity, std::size_t{1000});
            EXPECT_EQ(idle.count(), std::size_t{0});
            EXPECT_EQ(idle.bytes(), std::size_t{0});
        }

        TEST(Small_ScratchLargeIdle, ABlockSmallerThanTheRequestIsNotLent)
        {
            SushiBLAS::Detail::ScratchLargeIdle idle;
            ASSERT_EQ(idle.keep(block_of(1000)), nullptr);

            EXPECT_EQ(idle.take(1001), nullptr);
            EXPECT_EQ(idle.count(), std::size_t{1});
        }

        TEST(Small_ScratchLargeIdle, ABlockOfMoreThanTwiceTheRequestIsNotLent)
        {
            SushiBLAS::Detail::ScratchLargeIdle idle;
            ASSERT_EQ(idle.keep(block_of(2002)), nullptr);

            EXPECT_EQ(idle.take(1000), nullptr);
            EXPECT_NE(idle.take(1001), nullptr);
        }

        TEST(Small_ScratchLargeIdle, TheSmallestBlockThatHoldsTheRequestIsLent)
        {
            SushiBLAS::Detail::ScratchLargeIdle idle;
            ASSERT_EQ(idle.keep(block_of(1800)), nullptr);
            ASSERT_EQ(idle.keep(block_of(1200)), nullptr);
            ASSERT_EQ(idle.keep(block_of(1500)), nullptr);

            const std::unique_ptr<SushiBLAS::Detail::ScratchBlock> lent = idle.take(1000);

            ASSERT_NE(lent, nullptr);
            EXPECT_EQ(lent->capacity, std::size_t{1200});
            EXPECT_EQ(idle.bytes(), std::size_t{3300});
        }

        TEST(Small_ScratchLargeIdle, ABlockThatWouldPassTheCeilingOfBytesIsHandedBack)
        {
            SushiBLAS::Detail::ScratchLargeIdle idle;
            const std::size_t ceiling = SushiBLAS::Detail::K_SCRATCH_LARGE_IDLE_BYTES;
            ASSERT_EQ(idle.keep(block_of(ceiling - 10)), nullptr);

            const std::unique_ptr<SushiBLAS::Detail::ScratchBlock> refused = idle.keep(block_of(11));

            EXPECT_NE(refused, nullptr);
            EXPECT_EQ(idle.keep(block_of(10)), nullptr);
            EXPECT_EQ(idle.bytes(), ceiling);
        }

        TEST(Small_ScratchLargeIdle, ABlockPastTheMostIdleBlocksIsHandedBack)
        {
            SushiBLAS::Detail::ScratchLargeIdle idle;
            const std::size_t most = SushiBLAS::Detail::K_SCRATCH_LARGE_IDLE_BLOCKS;
            std::size_t kept = 0;
            while (kept < most && idle.keep(block_of(8192)) == nullptr)
                ++kept;
            ASSERT_EQ(kept, most);

            EXPECT_NE(idle.keep(block_of(8192)), nullptr);
            EXPECT_EQ(idle.count(), most);
        }

        TEST(Small_ScratchLargeIdle, ReleasingMovesEveryIdleBlockOut)
        {
            SushiBLAS::Detail::ScratchLargeIdle idle;
            ASSERT_EQ(idle.keep(block_of(8192)), nullptr);
            ASSERT_EQ(idle.keep(block_of(9000)), nullptr);
            std::vector<std::unique_ptr<SushiBLAS::Detail::ScratchBlock>> released;

            idle.release_into(released);

            EXPECT_EQ(released.size(), std::size_t{2});
            EXPECT_EQ(idle.count(), std::size_t{0});
            EXPECT_EQ(idle.bytes(), std::size_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS