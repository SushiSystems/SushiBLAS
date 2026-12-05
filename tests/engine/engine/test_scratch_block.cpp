/**************************************************************************/
/* test_scratch_block.cpp                                                 */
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
 * @file test_scratch_block.cpp
 * @brief Tests the state a scratch block starts in.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/scratch_block.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_ScratchBlock, ANewBlockIsAboveTheClassesAndHoldsNothing)
        {
            const SushiBLAS::Detail::ScratchBlock block;

            EXPECT_EQ(block.size_class, SushiBLAS::Detail::K_SCRATCH_UNPOOLED);
            EXPECT_EQ(block.capacity, std::size_t{0});
            EXPECT_EQ(block.handles.load(), std::int32_t{0});
            EXPECT_FALSE(static_cast<bool>(block.storage));
            EXPECT_FALSE(static_cast<bool>(block.shelf));
        }

        TEST(Small_ScratchBlock, TheClassOfAnUnpooledBlockIsOnePastTheLastClass)
        {
            EXPECT_EQ(SushiBLAS::Detail::K_SCRATCH_UNPOOLED, SushiBLAS::Detail::K_SCRATCH_CLASS_COUNT);
        }
    } // namespace Test
} // namespace SushiBLAS