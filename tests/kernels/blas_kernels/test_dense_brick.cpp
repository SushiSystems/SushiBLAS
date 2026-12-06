/**************************************************************************/
/* test_dense_brick.cpp                                                   */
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
 * @file test_dense_brick.cpp
 * @brief Tests that DenseBrick reads, windows and walks a hand-written dense matrix in both layouts, transposed and conjugated.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief Returns the matrix [1 2 3; 4 5 6; 7 8 9] stored row by row, or column by column.
            [[nodiscard]] std::vector<double> matrix_values(bool column_major)
            {
                return column_major ? std::vector<double>{1, 4, 7, 2, 5, 8, 3, 6, 9}
                                    : std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9};
            }

            /// @brief Returns the layout the matrix of matrix_values is stored in.
            [[nodiscard]] Core::Layout layout_of(bool column_major)
            {
                return column_major ? Core::Layout::ColumnMajor : Core::Layout::RowMajor;
            }

            /// @brief Returns the brick of the 3 x 3 matrix, read as op(X) under trans.
            [[nodiscard]] Kernels::DenseBrick brick_of(bool column_major, Core::Transpose trans)
            {
                return Kernels::DenseBrick{Kernels::operand_access(layout_of(column_major), trans, 3)};
            }
        } // namespace

        /// @brief Runs DenseBrick on the matrix stored row by row (false) and column by column (true).
        class Small_DenseBrick : public ::testing::TestWithParam<bool>
        {

        };

        TEST_P(Small_DenseBrick, ReadsEachRowAndColumnOfTheMatrix)
        {
            const std::vector<double> p = matrix_values(GetParam());
            const Kernels::DenseBrick brick = brick_of(GetParam(), Core::Transpose::NoTrans);

            EXPECT_EQ(brick.at(p.data(), 0, 0), 1.0);
            EXPECT_EQ(brick.at(p.data(), 0, 2), 3.0);
            EXPECT_EQ(brick.at(p.data(), 1, 1), 5.0);
            EXPECT_EQ(brick.at(p.data(), 2, 0), 7.0);
            EXPECT_EQ(brick.at(p.data(), 2, 2), 9.0);
        }

        TEST_P(Small_DenseBrick, IndexNamesTheStoredPositionOfAnElement)
        {
            const std::vector<double> p = matrix_values(GetParam());
            const Kernels::DenseBrick brick = brick_of(GetParam(), Core::Transpose::NoTrans);

            EXPECT_EQ(p[static_cast<std::size_t>(brick.index(1, 2))], 6.0);
            EXPECT_EQ(p[static_cast<std::size_t>(brick.index(2, 1))], 8.0);
        }

        TEST_P(Small_DenseBrick, ATransposedBrickReadsTheTransposeOfTheMatrix)
        {
            const std::vector<double> p = matrix_values(GetParam());
            const Kernels::DenseBrick brick = brick_of(GetParam(), Core::Transpose::Trans);

            EXPECT_EQ(brick.at(p.data(), 0, 1), 4.0);
            EXPECT_EQ(brick.at(p.data(), 2, 0), 3.0);
            EXPECT_EQ(brick.at(p.data(), 1, 1), 5.0);
        }

        TEST_P(Small_DenseBrick, TransposedReturnsTheBrickOfTheTranspose)
        {
            const std::vector<double> p = matrix_values(GetParam());
            const Kernels::DenseBrick brick =
                brick_of(GetParam(), Core::Transpose::NoTrans).transposed();

            EXPECT_EQ(brick.at(p.data(), 0, 1), 4.0);
            EXPECT_EQ(brick.at(p.data(), 2, 0), 3.0);
        }

        TEST_P(Small_DenseBrick, TheWindowOfARowIsTheWholeRowWithACursorOnItsFirstColumn)
        {
            const std::vector<double> p = matrix_values(GetParam());
            const Kernels::DenseBrick brick = brick_of(GetParam(), Core::Transpose::NoTrans);

            const Kernels::RowSpan<Kernels::RowCursor> span = brick.window(1, 3);

            EXPECT_EQ(span.first, 0);
            EXPECT_EQ(span.count, 3);
            EXPECT_EQ(span.last(), 3);
            EXPECT_EQ(brick.at(p.data(), 1, span.first, span.cursor), 4.0);
        }

        TEST_P(Small_DenseBrick, AdvancingACursorWalksTheRowRightAndRetreatingWalksItBack)
        {
            const std::vector<double> p = matrix_values(GetParam());
            const Kernels::DenseBrick brick = brick_of(GetParam(), Core::Transpose::NoTrans);
            Kernels::RowCursor walk = brick.cursor(1, 0);

            EXPECT_EQ(brick.at(p.data(), 1, 0, walk), 4.0);
            brick.advance(walk, 1, 0);
            EXPECT_EQ(brick.at(p.data(), 1, 1, walk), 5.0);
            brick.advance(walk, 1, 1);
            EXPECT_EQ(brick.at(p.data(), 1, 2, walk), 6.0);
            brick.retreat(walk, 1, 2);
            EXPECT_EQ(brick.at(p.data(), 1, 1, walk), 5.0);
        }

        TEST_P(Small_DenseBrick, ACursorStartedMidRowReadsThatElement)
        {
            const std::vector<double> p = matrix_values(GetParam());
            const Kernels::DenseBrick brick = brick_of(GetParam(), Core::Transpose::NoTrans);

            const Kernels::RowCursor walk = brick.cursor(2, 1);

            EXPECT_EQ(brick.at(p.data(), 2, 1, walk), 8.0);
        }

        TEST_P(Small_DenseBrick, ContiguityFollowsTheAxisTheLayoutStoresAdjacent)
        {
            const Kernels::DenseBrick brick = brick_of(GetParam(), Core::Transpose::NoTrans);

            EXPECT_EQ(brick.contiguous_rows(), !GetParam());
            EXPECT_EQ(brick.contiguous_columns(), GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(Layouts, Small_DenseBrick, ::testing::Bool(),
                                 [](const ::testing::TestParamInfo<bool>& info)
                                 {
                                     return info.param ? "ColumnMajor" : "RowMajor";
                                 });

        TEST(Small_DenseBrick_Complex, ConjTransReadsTheConjugateOfTheTranspose)
        {
            const std::vector<Complex> p = {Complex(1, 2), Complex(3, -1), Complex(5, 4),
                                            Complex(7, -6)};
            const Kernels::DenseBrick brick{
                Kernels::operand_access(Core::Layout::RowMajor, Core::Transpose::ConjTrans, 2)};

            EXPECT_EQ(brick.at(p.data(), 0, 1), Complex(5, -4));
            EXPECT_EQ(brick.at(p.data(), 1, 0), Complex(3, 1));
            EXPECT_EQ(brick.at(p.data(), 0, 0), Complex(1, -2));
            EXPECT_TRUE(brick.conjugated());
        }

        TEST(Small_DenseBrick_Complex, TransposedKeepsTheConjugation)
        {
            const Kernels::DenseBrick conjugating{Kernels::OperandAccess{2, 1, true}};
            const Kernels::DenseBrick plain{Kernels::OperandAccess{2, 1, false}};

            EXPECT_TRUE(conjugating.transposed().conjugated());
            EXPECT_FALSE(plain.transposed().conjugated());
        }

        TEST(Small_DenseBrick_Complex, ACursorReadConjugatesLikeACoordinateRead)
        {
            const std::vector<Complex> p = {Complex(1, 2), Complex(3, -1)};
            const Kernels::DenseBrick brick{Kernels::OperandAccess{2, 1, true}};
            Kernels::RowCursor walk = brick.cursor(0, 0);

            brick.advance(walk, 0, 0);

            EXPECT_EQ(brick.at(p.data(), 0, 1, walk), Complex(3, 1));
        }
    } // namespace Test
} // namespace SushiBLAS
