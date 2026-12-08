/**************************************************************************/
/* test_packed_cells.cpp                                                  */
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
 * @file test_packed_cells.cpp
 * @brief Tests that PackedCells covers the whole square, holds the stored triangle, and gives the element and the packed offset of a work-item pair against a hand listing.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/packed_cells.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /**
             * @brief Holds a layout, a triangle, the packed storage of [1 2 3; 4 5 6; 7 8 9] in them,
             *        and a first work-item index whose second index walks one stored line.
             */
            struct PackedCellsRow
            {
                Core::Layout layout;
                Core::Uplo uplo;
                std::vector<double> storage;
                int64_t line;
            };

            /// @brief Names a row after its layout and its triangle.
            std::string row_name(const ::testing::TestParamInfo<PackedCellsRow>& info)
            {
                const std::string layout =
                    info.param.layout == Core::Layout::RowMajor ? "RowMajor" : "ColumnMajor";
                return layout + (info.param.uplo == Core::Uplo::Upper ? "Upper" : "Lower");
            }

            /// @brief Returns the cells of a row.
            [[nodiscard]] Kernels::PackedCells cells_of(const PackedCellsRow& row)
            {
                return Kernels::PackedCells{
                    Kernels::packed_access(row.layout, row.uplo, Core::Transpose::NoTrans, 3)};
            }

            /// @brief Returns the packed offset of the element a work-item pair visits.
            [[nodiscard]] int64_t offset_of(const Kernels::PackedCells& cells, int64_t first,
                                            int64_t second)
            {
                const Kernels::Indexing::GridCoord at = cells.coord(first, second);
                return cells.index(at.row, at.col);
            }
        } // namespace

        /// @brief Runs PackedCells over one layout and one stored triangle at a time.
        class Small_PackedCells : public ::testing::TestWithParam<PackedCellsRow>
        {

        };

        TEST_P(Small_PackedCells, BothExtentsAreTheOrderSoTheLaunchCoversTheSquare)
        {
            const Kernels::PackedCells cells = cells_of(GetParam());

            EXPECT_EQ(cells.extent0(), std::size_t{3});
            EXPECT_EQ(cells.extent1(), std::size_t{3});
        }

        TEST_P(Small_PackedCells, HoldsTheStoredTriangleWithItsDiagonal)
        {
            const Kernels::PackedCells cells = cells_of(GetParam());
            const bool upper = GetParam().uplo == Core::Uplo::Upper;

            EXPECT_TRUE(cells.holds(0, 0));
            EXPECT_TRUE(cells.holds(1, 1));
            EXPECT_TRUE(cells.holds(2, 2));
            EXPECT_EQ(cells.holds(0, 2), upper);
            EXPECT_EQ(cells.holds(2, 0), !upper);
        }

        TEST_P(Small_PackedCells, TheOffsetOfAHeldElementIsItsPlaceInTheStorage)
        {
            const std::vector<double>& p = GetParam().storage;
            const Kernels::PackedCells cells = cells_of(GetParam());
            const bool upper = GetParam().uplo == Core::Uplo::Upper;

            EXPECT_EQ(p[static_cast<std::size_t>(cells.index(0, 0))], 1.0);
            EXPECT_EQ(p[static_cast<std::size_t>(cells.index(1, 1))], 5.0);
            EXPECT_EQ(p[static_cast<std::size_t>(cells.index(2, 2))], 9.0);
            EXPECT_EQ(p[static_cast<std::size_t>(upper ? cells.index(1, 2) : cells.index(2, 1))],
                      upper ? 6.0 : 8.0);
        }

        TEST_P(Small_PackedCells, TheFastIndexWalksOneStoredLineWithAdjacentOffsets)
        {
            const Kernels::PackedCells cells = cells_of(GetParam());
            const int64_t line = GetParam().line;

            EXPECT_EQ(offset_of(cells, line, 1) - offset_of(cells, line, 0), 1);
        }

        INSTANTIATE_TEST_SUITE_P(
            LayoutsAndTriangles, Small_PackedCells,
            ::testing::Values(
                PackedCellsRow{Core::Layout::ColumnMajor, Core::Uplo::Upper, {1, 2, 5, 3, 6, 9}, 2},
                PackedCellsRow{Core::Layout::ColumnMajor, Core::Uplo::Lower, {1, 4, 7, 5, 8, 9}, 0},
                PackedCellsRow{Core::Layout::RowMajor, Core::Uplo::Upper, {1, 2, 3, 5, 6, 9}, 0},
                PackedCellsRow{Core::Layout::RowMajor, Core::Uplo::Lower, {1, 4, 5, 7, 8, 9}, 2}),
            row_name);

        TEST(Small_PackedCellsCoord, ARowPackedPairIsTheRowThenTheColumn)
        {
            const Kernels::PackedCells cells{Kernels::packed_access(
                Core::Layout::RowMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 3)};

            EXPECT_EQ(cells.coord(0, 2).row, 0);
            EXPECT_EQ(cells.coord(0, 2).col, 2);
        }

        TEST(Small_PackedCellsCoord, AColumnPackedPairIsTheColumnThenTheRow)
        {
            const Kernels::PackedCells cells{Kernels::packed_access(
                Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 3)};

            EXPECT_EQ(cells.coord(0, 2).row, 2);
            EXPECT_EQ(cells.coord(0, 2).col, 0);
        }

        TEST(Small_PackedCellsCoord, ARowPackedTriangleRunsTheSlowIndexOverRows)
        {
            const Kernels::PackedCells cells{Kernels::packed_access(
                Core::Layout::RowMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 3)};

            EXPECT_TRUE(cells.rows_are_slow());
        }

        TEST(Small_PackedCellsCoord, AColumnPackedTriangleRunsTheSlowIndexOverColumns)
        {
            const Kernels::PackedCells cells{Kernels::packed_access(
                Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 3)};

            EXPECT_FALSE(cells.rows_are_slow());
        }
    } // namespace Test
} // namespace SushiBLAS
