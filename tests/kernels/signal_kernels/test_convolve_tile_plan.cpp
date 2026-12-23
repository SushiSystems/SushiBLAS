/**************************************************************************/
/* test_convolve_tile_plan.cpp                                            */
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
 * @file test_convolve_tile_plan.cpp
 * @brief Tests the local slots and bytes of the convolution tile, on the host.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/signal_kernels/convolve_tile_plan.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace Indexing = Kernels::Indexing;

        TEST(Small_ConvolveTilePlan, EightInputsShareARunOfSlotsAndTheNinthSkipsOne)
        {
            EXPECT_EQ(Indexing::convolve_tile_slot(std::int64_t{7}), std::int64_t{7});
            EXPECT_EQ(Indexing::convolve_tile_slot(std::int64_t{8}), std::int64_t{9});
        }

        TEST(Small_ConvolveTilePlan, ItemsEightOutputsApartReadSlotsNineApart)
        {
            EXPECT_EQ(Indexing::convolve_tile_slot(std::int64_t{126}), std::int64_t{141});
            EXPECT_EQ(Indexing::convolve_tile_slot(std::int64_t{118}), std::int64_t{132});
        }

        TEST(Small_ConvolveTilePlan, ThirtyTwoBitSlotsMatchSixtyFourBitOnes)
        {
            EXPECT_EQ(Indexing::convolve_tile_slot(std::uint32_t{2109}), std::uint32_t{2372});
        }

        TEST(Small_ConvolveTilePlan, ATileStagesItsOutputsAndTheTapsLessOne)
        {
            EXPECT_EQ(Indexing::convolve_tile_inputs(256, 63), std::int64_t{2110});
        }

        TEST(Small_ConvolveTilePlan, TheStagedInputsTakeTheSlotOfTheLastOnePlusOne)
        {
            EXPECT_EQ(Indexing::convolve_tile_slots(256, 63), std::int64_t{2373});
        }

        TEST(Small_ConvolveTilePlan, TheLocalBytesHoldTheSlotsAndTheTaps)
        {
            EXPECT_EQ(Indexing::convolve_tile_local_bytes(256, 63, 4), std::size_t{9744});
        }
    } // namespace Test
} // namespace SushiBLAS
