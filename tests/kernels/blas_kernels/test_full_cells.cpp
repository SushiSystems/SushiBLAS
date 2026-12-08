/**************************************************************************/
/* test_full_cells.cpp                                                    */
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
 * @file test_full_cells.cpp
 * @brief Tests that FullCells gives the extents, the element of a work-item pair, the holds answer and the offset of a dense matrix against a hand listing.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/full_cells.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Checks that a coordinate is element (row, col).
            void expect_cell(const Kernels::Indexing::GridCoord& at, int64_t row, int64_t col)
            {
                EXPECT_EQ(at.row, row);
                EXPECT_EQ(at.col, col);
            }
        } // namespace

        TEST(Small_FullCells, ARowMajorMatrixRunsTheSlowIndexOverRowsAndTheFastOneOverColumns)
        {
            const Kernels::FullCells cells{true, 2, 3, 4};

            EXPECT_EQ(cells.extent0(), std::size_t{2});
            EXPECT_EQ(cells.extent1(), std::size_t{3});
        }

        TEST(Small_FullCells, AColumnMajorMatrixRunsTheSlowIndexOverColumnsAndTheFastOneOverRows)
        {
            const Kernels::FullCells cells{false, 2, 3, 2};

            EXPECT_EQ(cells.extent0(), std::size_t{3});
            EXPECT_EQ(cells.extent1(), std::size_t{2});
        }

        TEST(Small_FullCells, ARowMajorMatrixSaysItsRowsAreSlow)
        {
            EXPECT_TRUE((Kernels::FullCells{true, 2, 3, 4}.rows_are_slow()));
        }

        TEST(Small_FullCells, AColumnMajorMatrixSaysItsRowsAreNotSlow)
        {
            EXPECT_FALSE((Kernels::FullCells{false, 2, 3, 2}.rows_are_slow()));
        }

        TEST(Small_FullCells, ARowMajorPairIsTheRowThenTheColumn)
        {
            const Kernels::FullCells cells{true, 2, 3, 3};

            expect_cell(cells.coord(0, 0), 0, 0);
            expect_cell(cells.coord(0, 2), 0, 2);
            expect_cell(cells.coord(1, 0), 1, 0);
            expect_cell(cells.coord(1, 2), 1, 2);
        }

        TEST(Small_FullCells, AColumnMajorPairIsTheColumnThenTheRow)
        {
            const Kernels::FullCells cells{false, 2, 3, 2};

            expect_cell(cells.coord(0, 0), 0, 0);
            expect_cell(cells.coord(0, 1), 1, 0);
            expect_cell(cells.coord(2, 0), 0, 2);
            expect_cell(cells.coord(2, 1), 1, 2);
        }

        TEST(Small_FullCells, EveryElementIsHeld)
        {
            const Kernels::FullCells cells{true, 2, 3, 3};

            EXPECT_TRUE(cells.holds(0, 0));
            EXPECT_TRUE(cells.holds(1, 0));
            EXPECT_TRUE(cells.holds(0, 2));
            EXPECT_TRUE(cells.holds(1, 2));
        }

        TEST(Small_FullCells, ARowMajorOffsetStepsByTheLeadingDimensionDownARow)
        {
            const Kernels::FullCells cells{true, 3, 5, 7};

            EXPECT_EQ(cells.index(0, 0), 0);
            EXPECT_EQ(cells.index(1, 2), 9);
            EXPECT_EQ(cells.index(2, 4), 18);
        }

        TEST(Small_FullCells, AColumnMajorOffsetStepsByTheLeadingDimensionAlongAColumn)
        {
            const Kernels::FullCells cells{false, 3, 5, 7};

            EXPECT_EQ(cells.index(0, 0), 0);
            EXPECT_EQ(cells.index(1, 2), 15);
            EXPECT_EQ(cells.index(2, 4), 30);
        }

        TEST(Small_FullCells, TheFastIndexWalksAdjacentElementsInEitherLayout)
        {
            const Kernels::FullCells row_major{true, 3, 5, 7};
            const Kernels::FullCells column_major{false, 3, 5, 7};

            EXPECT_EQ(row_major.index(row_major.coord(2, 3).row, row_major.coord(2, 3).col) -
                          row_major.index(row_major.coord(2, 2).row, row_major.coord(2, 2).col),
                      1);
            EXPECT_EQ(column_major.index(column_major.coord(2, 1).row,
                                         column_major.coord(2, 1).col) -
                          column_major.index(column_major.coord(2, 0).row,
                                             column_major.coord(2, 0).col),
                      1);
        }
    } // namespace Test
} // namespace SushiBLAS
