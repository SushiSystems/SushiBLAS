/**************************************************************************/
/* test_packed_brick.cpp                                                  */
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
 * @file test_packed_brick.cpp
 * @brief Tests that PackedBrick reads, windows and walks a hand-written packed triangle in both layouts and both triangles.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/packed_brick.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /**
             * @brief Holds a layout, a triangle, the packed storage of the matrix [1 2 3; 4 5 6; 7 8 9]
             *        in them, and one stored element off the diagonal.
             */
            struct PackedRow
            {
                Core::Layout layout;
                Core::Uplo uplo;
                std::vector<double> storage;
                int64_t off_row;
                int64_t off_col;
                double off_value;
            };

            /// @brief Names a row after its layout and its triangle.
            std::string packed_row_name(const ::testing::TestParamInfo<PackedRow>& info)
            {
                const std::string layout =
                    info.param.layout == Core::Layout::RowMajor ? "RowMajor" : "ColumnMajor";
                return layout + (info.param.uplo == Core::Uplo::Upper ? "Upper" : "Lower");
            }

            /// @brief Returns the brick of a row, read as X.
            [[nodiscard]] Kernels::PackedBrick brick_of(const PackedRow& row)
            {
                return Kernels::PackedBrick{
                    Kernels::packed_access(row.layout, row.uplo, Core::Transpose::NoTrans, 3)};
            }

            /// @brief Returns the stored elements of one row of the brick, walking its window from the left.
            [[nodiscard]] std::vector<double> walk_row(const Kernels::PackedBrick& brick,
                                                       const std::vector<double>& p, int64_t row)
            {
                Kernels::RowSpan<Kernels::RowCursor> span = brick.window(row, 3);
                std::vector<double> values;
                for (int64_t k = span.first; k < span.last(); ++k)
                {
                    values.push_back(brick.at(p.data(), row, k, span.cursor));
                    brick.advance(span.cursor, row, k);
                }
                return values;
            }

            /// @brief Returns the stored elements of one row of the brick, walking its window from the right.
            [[nodiscard]] std::vector<double> walk_row_back(const Kernels::PackedBrick& brick,
                                                            const std::vector<double>& p,
                                                            int64_t row)
            {
                const Kernels::RowSpan<Kernels::RowCursor> span = brick.window(row, 3);
                Kernels::RowCursor walk = brick.cursor(row, span.last() - 1);
                std::vector<double> values;
                for (int64_t k = span.last() - 1; k >= span.first; --k)
                {
                    values.push_back(brick.at(p.data(), row, k, walk));
                    brick.retreat(walk, row, k);
                }
                return values;
            }

            /// @brief Returns whether the row stores the upper triangle.
            [[nodiscard]] bool is_upper(const PackedRow& row)
            {
                return row.uplo == Core::Uplo::Upper;
            }
        } // namespace

        /// @brief Runs PackedBrick on one layout and triangle of the 3 x 3 matrix at a time.
        class Small_PackedBrick : public ::testing::TestWithParam<PackedRow>
        {

        };

        TEST_P(Small_PackedBrick, ReadsEveryStoredElementOfTheTriangle)
        {
            const std::vector<double>& p = GetParam().storage;
            const Kernels::PackedBrick brick = brick_of(GetParam());

            EXPECT_EQ(brick.at(p.data(), 0, 0), 1.0);
            EXPECT_EQ(brick.at(p.data(), 1, 1), 5.0);
            EXPECT_EQ(brick.at(p.data(), 2, 2), 9.0);
            EXPECT_EQ(brick.at(p.data(), GetParam().off_row, GetParam().off_col),
                      GetParam().off_value);
        }

        TEST_P(Small_PackedBrick, IndexNamesTheStoredPositionOfAnElement)
        {
            const std::vector<double>& p = GetParam().storage;
            const Kernels::PackedBrick brick = brick_of(GetParam());

            EXPECT_EQ(p[static_cast<std::size_t>(brick.index(1, 1))], 5.0);
            EXPECT_EQ(p[static_cast<std::size_t>(brick.index(GetParam().off_row,
                                                             GetParam().off_col))],
                      GetParam().off_value);
        }

        TEST_P(Small_PackedBrick, TheWindowOfARowIsItsPartOfTheStoredTriangle)
        {
            const Kernels::PackedBrick brick = brick_of(GetParam());
            const bool upper = is_upper(GetParam());

            EXPECT_EQ(brick.window(0, 3).first, 0);
            EXPECT_EQ(brick.window(0, 3).count, upper ? 3 : 1);
            EXPECT_EQ(brick.window(1, 3).first, upper ? 1 : 0);
            EXPECT_EQ(brick.window(1, 3).count, 2);
            EXPECT_EQ(brick.window(2, 3).first, upper ? 2 : 0);
            EXPECT_EQ(brick.window(2, 3).count, upper ? 1 : 3);
        }

        TEST_P(Small_PackedBrick, AdvancingACursorWalksEveryRowOfTheTriangleFromTheLeft)
        {
            const std::vector<double>& p = GetParam().storage;
            const Kernels::PackedBrick brick = brick_of(GetParam());
            const bool upper = is_upper(GetParam());

            EXPECT_EQ(walk_row(brick, p, 0), upper ? (std::vector<double>{1, 2, 3})
                                                   : (std::vector<double>{1}));
            EXPECT_EQ(walk_row(brick, p, 1), upper ? (std::vector<double>{5, 6})
                                                   : (std::vector<double>{4, 5}));
            EXPECT_EQ(walk_row(brick, p, 2), upper ? (std::vector<double>{9})
                                                   : (std::vector<double>{7, 8, 9}));
        }

        TEST_P(Small_PackedBrick, RetreatingACursorWalksEveryRowOfTheTriangleFromTheRight)
        {
            const std::vector<double>& p = GetParam().storage;
            const Kernels::PackedBrick brick = brick_of(GetParam());
            const bool upper = is_upper(GetParam());

            EXPECT_EQ(walk_row_back(brick, p, 0), upper ? (std::vector<double>{3, 2, 1})
                                                        : (std::vector<double>{1}));
            EXPECT_EQ(walk_row_back(brick, p, 1), upper ? (std::vector<double>{6, 5})
                                                        : (std::vector<double>{5, 4}));
            EXPECT_EQ(walk_row_back(brick, p, 2), upper ? (std::vector<double>{9})
                                                        : (std::vector<double>{9, 8, 7}));
        }

        TEST_P(Small_PackedBrick, ATransposedBrickReadsTheOtherTriangleAndNamesIt)
        {
            const std::vector<double>& p = GetParam().storage;
            const Kernels::PackedBrick brick = brick_of(GetParam()).transposed();

            EXPECT_EQ(brick.at(p.data(), GetParam().off_col, GetParam().off_row),
                      GetParam().off_value);
            EXPECT_EQ(brick.stores_upper(), !is_upper(GetParam()));
        }

        TEST_P(Small_PackedBrick, NamesTheTriangleItStores)
        {
            const Kernels::PackedBrick brick = brick_of(GetParam());

            EXPECT_EQ(brick.stores_upper(), is_upper(GetParam()));
        }

        TEST_P(Small_PackedBrick, ARowHasNoSingleStrideAndContiguityFollowsTheLayout)
        {
            const Kernels::PackedBrick brick = brick_of(GetParam());
            const bool by_rows = GetParam().layout == Core::Layout::RowMajor;

            EXPECT_FALSE(Kernels::PackedBrick::K_STRIDED);
            EXPECT_EQ(brick.contiguous_rows(), by_rows);
            EXPECT_EQ(brick.contiguous_columns(), !by_rows);
        }

        INSTANTIATE_TEST_SUITE_P(
            LayoutsAndTriangles, Small_PackedBrick,
            ::testing::Values(
                PackedRow{Core::Layout::ColumnMajor, Core::Uplo::Upper, {1, 2, 5, 3, 6, 9}, 0, 2, 3.0},
                PackedRow{Core::Layout::ColumnMajor, Core::Uplo::Lower, {1, 4, 7, 5, 8, 9}, 2, 0, 7.0},
                PackedRow{Core::Layout::RowMajor, Core::Uplo::Upper, {1, 2, 3, 5, 6, 9}, 0, 2, 3.0},
                PackedRow{Core::Layout::RowMajor, Core::Uplo::Lower, {1, 4, 5, 7, 8, 9}, 2, 0, 7.0}),
            packed_row_name);

        TEST(Small_PackedBrickComplex, ConjTransReadsTheConjugateOfTheTransposedTriangle)
        {
            // Upper triangle [1+2i 3+4i; _ 5+6i], column by column.
            const std::vector<Complex> p = {Complex(1, 2), Complex(3, 4), Complex(5, 6)};
            const Kernels::PackedBrick brick{Kernels::packed_access(
                Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::ConjTrans, 2)};

            EXPECT_EQ(brick.at(p.data(), 1, 0), Complex(3, -4));
            EXPECT_EQ(brick.at(p.data(), 1, 1), Complex(5, -6));
            EXPECT_TRUE(brick.conjugated());
            EXPECT_FALSE(brick.stores_upper());
        }
    } // namespace Test
} // namespace SushiBLAS
