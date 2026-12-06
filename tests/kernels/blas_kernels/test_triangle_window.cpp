/**************************************************************************/
/* test_triangle_window.cpp                                               */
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
 * @file test_triangle_window.cpp
 * @brief Tests that TriangleWindow clips a row window to the upper or the lower triangle with the diagonal kept, and forwards every read to the wrapped brick.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/triangle_window.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Returns the dense brick of [1 2 3; 4 5 6; 7 8 9] stored row by row, clipped to a triangle.
            [[nodiscard]] Kernels::TriangleWindow<Kernels::DenseBrick> dense_window(bool upper)
            {
                return {Kernels::DenseBrick{Kernels::OperandAccess{3, 1, false}}, upper};
            }

            /// @brief Returns the band brick of [1 2 3 0; 4 5 6 7; 0 8 9 10; 0 0 11 12], clipped to a triangle.
            [[nodiscard]] Kernels::TriangleWindow<Kernels::BandBrick> band_window(bool upper)
            {
                return {Kernels::BandBrick{Kernels::band_access(
                            Core::Layout::ColumnMajor, Core::Transpose::NoTrans, 1, 2, 4)},
                        upper};
            }

            /// @brief Returns the packed brick of a 3 x 3 triangle stored by rows, clipped to a triangle.
            [[nodiscard]] Kernels::TriangleWindow<Kernels::PackedBrick> packed_window(
                Core::Uplo stored, bool upper)
            {
                return {Kernels::PackedBrick{Kernels::packed_access(
                            Core::Layout::RowMajor, stored, Core::Transpose::NoTrans, 3)},
                        upper};
            }

            /// @brief Returns the elements a window gives when walked from its first column to its last.
            template<typename Brick>
            [[nodiscard]] std::vector<double> walk_row(const Brick& brick,
                                                       const std::vector<double>& p, int64_t row,
                                                       int64_t cols)
            {
                Kernels::RowSpan<Kernels::RowCursor> span = brick.window(row, cols);
                std::vector<double> values;
                for (int64_t k = span.first; k < span.last(); ++k)
                {
                    values.push_back(brick.at(p.data(), row, k, span.cursor));
                    brick.advance(span.cursor, row, k);
                }
                return values;
            }

            /// @brief Returns [1 2 3; 4 5 6; 7 8 9] stored row by row.
            [[nodiscard]] std::vector<double> dense_values()
            {
                return {1, 2, 3, 4, 5, 6, 7, 8, 9};
            }
        } // namespace

        TEST(Small_TriangleWindow, TheUpperWindowOfADenseRowStartsAtTheDiagonal)
        {
            const auto brick = dense_window(true);

            EXPECT_EQ(brick.window(0, 3).first, 0);
            EXPECT_EQ(brick.window(0, 3).count, 3);
            EXPECT_EQ(brick.window(1, 3).first, 1);
            EXPECT_EQ(brick.window(1, 3).count, 2);
            EXPECT_EQ(brick.window(2, 3).first, 2);
            EXPECT_EQ(brick.window(2, 3).count, 1);
        }

        TEST(Small_TriangleWindow, TheLowerWindowOfADenseRowEndsAtTheDiagonal)
        {
            const auto brick = dense_window(false);

            EXPECT_EQ(brick.window(0, 3).first, 0);
            EXPECT_EQ(brick.window(0, 3).count, 1);
            EXPECT_EQ(brick.window(1, 3).first, 0);
            EXPECT_EQ(brick.window(1, 3).count, 2);
            EXPECT_EQ(brick.window(2, 3).first, 0);
            EXPECT_EQ(brick.window(2, 3).count, 3);
        }

        TEST(Small_TriangleWindow, WalkingTheUpperWindowReadsTheTriangleOfEachRow)
        {
            const std::vector<double> p = dense_values();
            const auto brick = dense_window(true);

            EXPECT_EQ(walk_row(brick, p, 0, 3), (std::vector<double>{1, 2, 3}));
            EXPECT_EQ(walk_row(brick, p, 1, 3), (std::vector<double>{5, 6}));
            EXPECT_EQ(walk_row(brick, p, 2, 3), (std::vector<double>{9}));
        }

        TEST(Small_TriangleWindow, WalkingTheLowerWindowReadsTheTriangleOfEachRow)
        {
            const std::vector<double> p = dense_values();
            const auto brick = dense_window(false);

            EXPECT_EQ(walk_row(brick, p, 0, 3), (std::vector<double>{1}));
            EXPECT_EQ(walk_row(brick, p, 1, 3), (std::vector<double>{4, 5}));
            EXPECT_EQ(walk_row(brick, p, 2, 3), (std::vector<double>{7, 8, 9}));
        }

        TEST(Small_TriangleWindow, AnUpperWindowPastTheLastColumnIsEmpty)
        {
            const auto brick = dense_window(true);

            EXPECT_EQ(brick.window(3, 3).first, 3);
            EXPECT_EQ(brick.window(3, 3).count, 0);
        }

        TEST(Small_TriangleWindow, TheUpperWindowOfABandRowIsTheBandFromTheDiagonalOn)
        {
            const auto brick = band_window(true);

            EXPECT_EQ(brick.window(0, 4).first, 0);
            EXPECT_EQ(brick.window(0, 4).count, 3);
            EXPECT_EQ(brick.window(1, 4).first, 1);
            EXPECT_EQ(brick.window(1, 4).count, 3);
            EXPECT_EQ(brick.window(2, 4).first, 2);
            EXPECT_EQ(brick.window(2, 4).count, 2);
            EXPECT_EQ(brick.window(3, 4).first, 3);
            EXPECT_EQ(brick.window(3, 4).count, 1);
        }

        TEST(Small_TriangleWindow, TheLowerWindowOfABandRowIsTheBandUpToTheDiagonal)
        {
            const auto brick = band_window(false);

            EXPECT_EQ(brick.window(0, 4).first, 0);
            EXPECT_EQ(brick.window(0, 4).count, 1);
            EXPECT_EQ(brick.window(1, 4).first, 0);
            EXPECT_EQ(brick.window(1, 4).count, 2);
            EXPECT_EQ(brick.window(2, 4).first, 1);
            EXPECT_EQ(brick.window(2, 4).count, 2);
            EXPECT_EQ(brick.window(3, 4).first, 2);
            EXPECT_EQ(brick.window(3, 4).count, 2);
        }

        TEST(Small_TriangleWindow, ClippingAPackedUpperTriangleToTheLowerOneKeepsOnlyTheDiagonal)
        {
            const auto brick = packed_window(Core::Uplo::Upper, false);

            EXPECT_EQ(brick.window(1, 3).first, 1);
            EXPECT_EQ(brick.window(1, 3).count, 1);
            EXPECT_EQ(brick.window(0, 3).first, 0);
            EXPECT_EQ(brick.window(0, 3).count, 1);
        }

        TEST(Small_TriangleWindow, ClippingAPackedLowerTriangleToTheUpperOneKeepsOnlyTheDiagonal)
        {
            const auto brick = packed_window(Core::Uplo::Lower, true);

            EXPECT_EQ(brick.window(1, 3).first, 1);
            EXPECT_EQ(brick.window(1, 3).count, 1);
            EXPECT_EQ(brick.window(2, 3).first, 2);
            EXPECT_EQ(brick.window(2, 3).count, 1);
        }

        TEST(Small_TriangleWindow, ReadsByCoordinatesAreNotClipped)
        {
            const std::vector<double> p = dense_values();
            const auto lower = dense_window(false);

            EXPECT_EQ(lower.at(p.data(), 0, 2), 3.0);
            EXPECT_EQ(lower.at(p.data(), 2, 0), 7.0);
        }

        TEST(Small_TriangleWindow, IndexAndCursorWalkAreTheWrappedBricks)
        {
            const std::vector<double> p = dense_values();
            const auto brick = dense_window(true);
            Kernels::RowCursor walk = brick.cursor(1, 0);

            brick.advance(walk, 1, 0);
            brick.advance(walk, 1, 1);
            brick.retreat(walk, 1, 2);

            EXPECT_EQ(p[static_cast<std::size_t>(brick.index(2, 1))], 8.0);
            EXPECT_EQ(brick.at(p.data(), 1, 1, walk), 5.0);
        }

        TEST(Small_TriangleWindow, TheCapabilitiesAndStorageQueriesAreTheWrappedBricks)
        {
            const Kernels::TriangleWindow<Kernels::DenseBrick> brick{
                Kernels::DenseBrick{Kernels::OperandAccess{1, 3, true}}, true};

            EXPECT_TRUE((std::is_same<Kernels::TriangleWindow<Kernels::DenseBrick>::Cursor,
                                      Kernels::RowCursor>::value));
            EXPECT_TRUE((Kernels::TriangleWindow<Kernels::DenseBrick>::K_STRIDED));
            EXPECT_FALSE((Kernels::TriangleWindow<Kernels::PackedBrick>::K_STRIDED));
            EXPECT_TRUE((Kernels::TriangleWindow<Kernels::DenseBrick>::K_WRITABLE));
            EXPECT_TRUE(brick.contiguous_columns());
            EXPECT_FALSE(brick.contiguous_rows());
            EXPECT_TRUE(brick.conjugated());
        }
    } // namespace Test
} // namespace SushiBLAS
