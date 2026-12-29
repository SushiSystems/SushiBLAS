/**************************************************************************/
/* test_scratch_recorded_hold.cpp                                         */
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
 * @file test_scratch_recorded_hold.cpp
 * @brief Tests the count of scratch the recordings of one device keep and its ceiling.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/scratch_recorded_hold.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_ScratchRecordedHold, BytesUpToTheCeilingAreCounted)
        {
            SushiBLAS::Detail::ScratchRecordedHold hold;

            EXPECT_TRUE(hold.add(SushiBLAS::Detail::K_SCRATCH_RECORDED_BYTES - 8));
            EXPECT_TRUE(hold.add(8));
            EXPECT_EQ(hold.bytes(), SushiBLAS::Detail::K_SCRATCH_RECORDED_BYTES);
        }

        TEST(Small_ScratchRecordedHold, BytesThatPassTheCeilingAreRefusedAndNotCounted)
        {
            SushiBLAS::Detail::ScratchRecordedHold hold;
            ASSERT_TRUE(hold.add(SushiBLAS::Detail::K_SCRATCH_RECORDED_BYTES - 8));

            EXPECT_FALSE(hold.add(9));
            EXPECT_EQ(hold.bytes(), SushiBLAS::Detail::K_SCRATCH_RECORDED_BYTES - 8);
        }

        TEST(Small_ScratchRecordedHold, RemovedBytesMakeRoomForOthers)
        {
            SushiBLAS::Detail::ScratchRecordedHold hold;
            ASSERT_TRUE(hold.add(SushiBLAS::Detail::K_SCRATCH_RECORDED_BYTES));

            hold.remove(16);

            EXPECT_TRUE(hold.add(16));
            EXPECT_FALSE(hold.add(1));
        }
    } // namespace Test
} // namespace SushiBLAS
