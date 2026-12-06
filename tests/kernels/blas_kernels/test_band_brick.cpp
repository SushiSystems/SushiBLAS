/**************************************************************************/
/* test_band_brick.cpp                                                    */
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
 * @file test_band_brick.cpp
 * @brief Tests that BandBrick reads, windows and walks a hand-written band matrix in both layouts, and names the triangle a triangular band stores.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief Marks a stored position no element of the band occupies; a read of it fails every comparison.
            constexpr double K_PAD = 99.0;

            /**
             * @brief Returns the band of [1 2 3 0; 4 5 6 7; 0 8 9 10; 0 0 11 12], one sub-diagonal and
             *        two super-diagonals, stored with a leading dimension of 4.
             */
            [[nodiscard]] std::vector<double> band_values(bool column_major)
            {
                return column_major
                           ? std::vector<double>{K_PAD, K_PAD, 1, 4, K_PAD, 2, 5, 8,
                                                 3, 6, 9, 11, 7, 10, 12, K_PAD}
                           : std::vector<double>{K_PAD, 1, 2, 3, 4, 5, 6, 7,
                                                 8, 9, 10, K_PAD, 11, 12, K_PAD, K_PAD};
            }

            /// @brief Returns the brick of that band, read as X.
            [[nodiscard]] Kernels::BandBrick brick_of(bool column_major)
            {
                return Kernels::BandBrick{Kernels::band_access(
                    column_major ? Core::Layout::ColumnMajor : Core::Layout::RowMajor,
                    Core::Transpose::NoTrans, 1, 2, 4)};
            }
        } // namespace

        /// @brief Runs BandBrick on the band stored row by row (false) and column by column (true).
        class Small_BandBrick : public ::testing::TestWithParam<bool>
        {

        };

        TEST_P(Small_BandBrick, ReadsTheElementsInsideTheBand)
        {
            const std::vector<double> p = band_values(GetParam());
            const Kernels::BandBrick brick = brick_of(GetParam());

            EXPECT_EQ(brick.at(p.data(), 0, 0), 1.0);
            EXPECT_EQ(brick.at(p.data(), 0, 2), 3.0);
            EXPECT_EQ(brick.at(p.data(), 1, 0), 4.0);
            EXPECT_EQ(brick.at(p.data(), 1, 3), 7.0);
            EXPECT_EQ(brick.at(p.data(), 2, 1), 8.0);
            EXPECT_EQ(brick.at(p.data(), 3, 2), 11.0);
            EXPECT_EQ(brick.at(p.data(), 3, 3), 12.0);
        }

        TEST_P(Small_BandBrick, IndexNamesTheStoredPositionOfAnElement)
        {
            const std::vector<double> p = band_values(GetParam());
            const Kernels::BandBrick brick = brick_of(GetParam());

            EXPECT_EQ(p[static_cast<std::size_t>(brick.index(1, 1))], 5.0);
            EXPECT_EQ(p[static_cast<std::size_t>(brick.index(2, 3))], 10.0);
        }

        TEST_P(Small_BandBrick, TheWindowOfARowIsItsStoredBandAndNoMore)
        {
            const Kernels::BandBrick brick = brick_of(GetParam());

            EXPECT_EQ(brick.window(0, 4).first, 0);
            EXPECT_EQ(brick.window(0, 4).count, 3);
            EXPECT_EQ(brick.window(1, 4).first, 0);
            EXPECT_EQ(brick.window(1, 4).count, 4);
            EXPECT_EQ(brick.window(2, 4).first, 1);
            EXPECT_EQ(brick.window(2, 4).count, 3);
            EXPECT_EQ(brick.window(3, 4).first, 2);
            EXPECT_EQ(brick.window(3, 4).count, 2);
        }

        TEST_P(Small_BandBrick, TheCursorOfAWindowStandsOnItsFirstStoredElement)
        {
            const std::vector<double> p = band_values(GetParam());
            const Kernels::BandBrick brick = brick_of(GetParam());

            const Kernels::RowSpan<Kernels::RowCursor> third = brick.window(2, 4);
            const Kernels::RowSpan<Kernels::RowCursor> fourth = brick.window(3, 4);

            EXPECT_EQ(brick.at(p.data(), 2, third.first, third.cursor), 8.0);
            EXPECT_EQ(brick.at(p.data(), 3, fourth.first, fourth.cursor), 11.0);
        }

        TEST_P(Small_BandBrick, AdvancingACursorWalksTheStoredBandOfARowAndRetreatingWalksItBack)
        {
            const std::vector<double> p = band_values(GetParam());
            const Kernels::BandBrick brick = brick_of(GetParam());
            Kernels::RowCursor walk = brick.window(1, 4).cursor;

            EXPECT_EQ(brick.at(p.data(), 1, 0, walk), 4.0);
            brick.advance(walk, 1, 0);
            EXPECT_EQ(brick.at(p.data(), 1, 1, walk), 5.0);
            brick.advance(walk, 1, 1);
            EXPECT_EQ(brick.at(p.data(), 1, 2, walk), 6.0);
            brick.advance(walk, 1, 2);
            EXPECT_EQ(brick.at(p.data(), 1, 3, walk), 7.0);
            brick.retreat(walk, 1, 3);
            EXPECT_EQ(brick.at(p.data(), 1, 2, walk), 6.0);
        }

        TEST_P(Small_BandBrick, ATransposedBrickReadsTheTransposeOfTheBand)
        {
            const std::vector<double> p = band_values(GetParam());
            const Kernels::BandBrick brick = brick_of(GetParam()).transposed();

            EXPECT_EQ(brick.at(p.data(), 0, 1), 4.0);
            EXPECT_EQ(brick.at(p.data(), 3, 1), 7.0);
            EXPECT_EQ(brick.at(p.data(), 2, 3), 11.0);
        }

        TEST_P(Small_BandBrick, TheTransposedBandHasTwoSubDiagonalsAndOneSuperDiagonal)
        {
            const Kernels::BandBrick brick = brick_of(GetParam()).transposed();

            EXPECT_EQ(brick.window(0, 4).count, 2);
            EXPECT_EQ(brick.window(3, 4).first, 1);
            EXPECT_EQ(brick.window(3, 4).count, 3);
        }

        TEST_P(Small_BandBrick, ContiguityFollowsTheAxisTheLayoutStoresAdjacent)
        {
            const Kernels::BandBrick brick = brick_of(GetParam());

            EXPECT_EQ(brick.contiguous_rows(), !GetParam());
            EXPECT_EQ(brick.contiguous_columns(), GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(Layouts, Small_BandBrick, ::testing::Bool(),
                                 [](const ::testing::TestParamInfo<bool>& info)
                                 {
                                     return info.param ? "ColumnMajor" : "RowMajor";
                                 });

        TEST(Small_BandBrickTriangle, AnUpperBandStoresTheUpperTriangle)
        {
            const Kernels::BandBrick brick{Kernels::triangle_band_access(
                Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 2, 3)};

            EXPECT_TRUE(brick.stores_upper());
        }

        TEST(Small_BandBrickTriangle, ALowerBandStoresTheLowerTriangle)
        {
            const Kernels::BandBrick brick{Kernels::triangle_band_access(
                Core::Layout::RowMajor, Core::Uplo::Lower, Core::Transpose::NoTrans, 2, 3)};

            EXPECT_FALSE(brick.stores_upper());
        }

        TEST(Small_BandBrickTriangle, TransposingAnUpperBandGivesALowerOne)
        {
            const Kernels::BandBrick brick{Kernels::triangle_band_access(
                Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::Trans, 2, 3)};

            EXPECT_FALSE(brick.stores_upper());
        }

        TEST(Small_BandBrickComplex, ConjTransReadsTheConjugateOfTheTransposedBand)
        {
            // [1+2i 3+4i; 0 5+6i], one super-diagonal, column-major with a leading dimension of 2.
            const std::vector<Complex> p = {Complex(K_PAD, K_PAD), Complex(1, 2), Complex(3, 4),
                                            Complex(5, 6)};
            const Kernels::BandBrick brick{Kernels::triangle_band_access(
                Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::ConjTrans, 1, 2)};

            EXPECT_EQ(brick.at(p.data(), 1, 0), Complex(3, -4));
            EXPECT_EQ(brick.at(p.data(), 1, 1), Complex(5, -6));
            EXPECT_TRUE(brick.conjugated());
        }
    } // namespace Test
} // namespace SushiBLAS
