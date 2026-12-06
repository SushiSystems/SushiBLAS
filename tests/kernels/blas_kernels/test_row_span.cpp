/**************************************************************************/
/* test_row_span.cpp                                                      */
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
 * @file test_row_span.cpp
 * @brief Tests that RowSpan holds a first column, a count and a cursor, and gives one past its last column.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/row_cursor.hpp>

#include <SushiBLAS/blas_kernels/row_span.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_RowSpan, LastIsOnePastTheLastColumnOfTheWindow)
        {
            const Kernels::RowSpan<Kernels::RowCursor> span{2, 3, Kernels::RowCursor{}};

            EXPECT_EQ(span.last(), 5);
        }

        TEST(Small_RowSpan, ASpanOfCountZeroEndsWhereItStarts)
        {
            const Kernels::RowSpan<Kernels::RowCursor> span{4, 0, Kernels::RowCursor{}};

            EXPECT_EQ(span.last(), 4);
        }

        TEST(Small_RowSpan, ADefaultSpanIsEmptyAndItsCursorStandsOnTheFirstElement)
        {
            const Kernels::RowSpan<Kernels::RowCursor> span{};

            EXPECT_EQ(span.first, 0);
            EXPECT_EQ(span.count, 0);
            EXPECT_EQ(span.last(), 0);
            EXPECT_EQ(span.cursor.offset, 0);
            EXPECT_EQ(span.cursor.step, 1);
            EXPECT_EQ(span.cursor.slope, 0);
        }

        TEST(Small_RowSpan, KeepsTheCursorItWasGiven)
        {
            const Kernels::RowSpan<Kernels::RowCursor> span{1, 2, Kernels::RowCursor{7, 3, 1}};

            EXPECT_EQ(span.cursor.offset, 7);
            EXPECT_EQ(span.cursor.step, 3);
            EXPECT_EQ(span.cursor.slope, 1);
        }
    } // namespace Test
} // namespace SushiBLAS
