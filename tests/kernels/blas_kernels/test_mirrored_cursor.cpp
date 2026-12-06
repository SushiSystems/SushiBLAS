/**************************************************************************/
/* test_mirrored_cursor.cpp                                               */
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
 * @file test_mirrored_cursor.cpp
 * @brief Tests that MirroredCursor holds one cursor left of the diagonal and one right of it, each moving alone.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/row_cursor.hpp>

#include <SushiBLAS/blas_kernels/mirrored_cursor.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_MirroredCursor, StartsWithBothCursorsOnTheFirstElement)
        {
            const Kernels::MirroredCursor<Kernels::RowCursor> walk{};

            EXPECT_EQ(walk.below.offset, 0);
            EXPECT_EQ(walk.below.step, 1);
            EXPECT_EQ(walk.above.offset, 0);
            EXPECT_EQ(walk.above.step, 1);
        }

        TEST(Small_MirroredCursor, KeepsTheBelowAndTheAboveCursorItWasGiven)
        {
            const Kernels::MirroredCursor<Kernels::RowCursor> walk{Kernels::RowCursor{2, 1, 0},
                                                                   Kernels::RowCursor{9, 4, 1}};

            EXPECT_EQ(walk.below.offset, 2);
            EXPECT_EQ(walk.above.offset, 9);
            EXPECT_EQ(walk.above.step, 4);
            EXPECT_EQ(walk.above.slope, 1);
        }

        TEST(Small_MirroredCursor, MovingTheAboveCursorLeavesTheBelowCursorWhereItStands)
        {
            Kernels::MirroredCursor<Kernels::RowCursor> walk{Kernels::RowCursor{2, 1, 0},
                                                             Kernels::RowCursor{9, 4, 1}};

            walk.above.advance();

            EXPECT_EQ(walk.above.offset, 13);
            EXPECT_EQ(walk.above.step, 5);
            EXPECT_EQ(walk.below.offset, 2);
            EXPECT_EQ(walk.below.step, 1);
        }
    } // namespace Test
} // namespace SushiBLAS
