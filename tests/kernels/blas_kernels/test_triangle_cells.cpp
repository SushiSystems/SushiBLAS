/**************************************************************************/
/* test_triangle_cells.cpp                                                */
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
 * @file test_triangle_cells.cpp
 * @brief Tests that TriangleCells covers the whole square, holds one triangle with its diagonal, and gives the element and the offset of a work-item pair against a hand listing.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/triangle_cells.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Returns what holds says of the nine elements of a 3 x 3 matrix, row by row.
            [[nodiscard]] std::vector<bool> held_cells(const Kernels::TriangleCells& cells)
            {
                std::vector<bool> held;
                for (int64_t i = 0; i < 3; ++i)
                    for (int64_t j = 0; j < 3; ++j)
                        held.push_back(cells.holds(i, j));
                return held;
            }
        } // namespace

        TEST(Small_TriangleCells, BothExtentsAreTheOrderSoTheLaunchCoversTheSquare)
        {
            const Kernels::TriangleCells cells{true, true, 5, 5};

            EXPECT_EQ(cells.extent0(), std::size_t{5});
            EXPECT_EQ(cells.extent1(), std::size_t{5});
        }

        TEST(Small_TriangleCells, ARowMajorTriangleSaysItsRowsAreSlow)
        {
            EXPECT_TRUE((Kernels::TriangleCells{true, false, 3, 3}.rows_are_slow()));
        }

        TEST(Small_TriangleCells, AColumnMajorTriangleSaysItsRowsAreNotSlow)
        {
            EXPECT_FALSE((Kernels::TriangleCells{false, false, 3, 3}.rows_are_slow()));
        }

        TEST(Small_TriangleCells, TheUpperTriangleHoldsTheDiagonalAndWhatIsAboveIt)
        {
            const Kernels::TriangleCells cells{true, true, 3, 3};

            EXPECT_EQ(held_cells(cells), (std::vector<bool>{true, true, true,
                                                            false, true, true,
                                                            false, false, true}));
        }

        TEST(Small_TriangleCells, TheLowerTriangleHoldsTheDiagonalAndWhatIsBelowIt)
        {
            const Kernels::TriangleCells cells{true, false, 3, 3};

            EXPECT_EQ(held_cells(cells), (std::vector<bool>{true, false, false,
                                                            true, true, false,
                                                            true, true, true}));
        }

        TEST(Small_TriangleCells, ARowMajorPairIsTheRowThenTheColumn)
        {
            const Kernels::TriangleCells cells{true, true, 3, 3};

            EXPECT_EQ(cells.coord(1, 2).row, 1);
            EXPECT_EQ(cells.coord(1, 2).col, 2);
            EXPECT_EQ(cells.coord(2, 0).row, 2);
            EXPECT_EQ(cells.coord(2, 0).col, 0);
        }

        TEST(Small_TriangleCells, AColumnMajorPairIsTheColumnThenTheRow)
        {
            const Kernels::TriangleCells cells{false, true, 3, 3};

            EXPECT_EQ(cells.coord(1, 2).row, 2);
            EXPECT_EQ(cells.coord(1, 2).col, 1);
            EXPECT_EQ(cells.coord(2, 0).row, 0);
            EXPECT_EQ(cells.coord(2, 0).col, 2);
        }

        TEST(Small_TriangleCells, ARowMajorOffsetStepsByTheLeadingDimensionDownARow)
        {
            const Kernels::TriangleCells cells{true, true, 3, 5};

            EXPECT_EQ(cells.index(0, 2), 2);
            EXPECT_EQ(cells.index(1, 1), 6);
            EXPECT_EQ(cells.index(2, 2), 12);
        }

        TEST(Small_TriangleCells, AColumnMajorOffsetStepsByTheLeadingDimensionAlongAColumn)
        {
            const Kernels::TriangleCells cells{false, true, 3, 5};

            EXPECT_EQ(cells.index(0, 2), 10);
            EXPECT_EQ(cells.index(1, 1), 6);
            EXPECT_EQ(cells.index(2, 2), 12);
        }

        TEST(Small_TriangleCells, ACellOutsideTheTriangleStillHasTheOffsetOfItsPlaceInTheSquare)
        {
            const Kernels::TriangleCells cells{true, true, 3, 3};

            EXPECT_FALSE(cells.holds(2, 0));
            EXPECT_EQ(cells.index(2, 0), 6);
        }
    } // namespace Test
} // namespace SushiBLAS
