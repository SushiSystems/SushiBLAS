/**************************************************************************/
/* test_unit_diagonal.cpp                                                 */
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
 * @file test_unit_diagonal.cpp
 * @brief Tests that UnitDiagonal reads one on the diagonal without loading it and every other element, window and cursor step from the wrapped brick.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/row_cursor.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief A brick that counts its reads and gives every element the value seven.
            struct CountingBrick
            {
                using Cursor = Kernels::RowCursor;

                static constexpr bool K_HAS_CURSOR = true;
                static constexpr bool K_STRIDED = true;
                static constexpr bool K_WRITABLE = true;

                int* reads = nullptr; /**< Counts the reads of an element. */

                /// @brief Counts one read and returns seven.
                template<typename T>
                T at(const T*, int64_t, int64_t) const
                {
                    ++*reads;
                    return T(7);
                }

                /// @brief Counts one read and returns seven.
                template<typename T>
                T at(const T*, int64_t, int64_t, const Cursor&) const
                {
                    ++*reads;
                    return T(7);
                }

                /// @brief Returns the whole row of three columns.
                Kernels::RowSpan<Cursor> window(int64_t, int64_t) const
                {
                    return Kernels::RowSpan<Cursor>{0, 3, Cursor{}};
                }

                /// @brief Returns a cursor on the first element.
                Cursor cursor(int64_t, int64_t) const
                {
                    return {};
                }

                /// @brief Moves the cursor right.
                void advance(Cursor& walk, int64_t, int64_t) const
                {
                    walk.advance();
                }

                /// @brief Moves the cursor left.
                void retreat(Cursor& walk, int64_t, int64_t) const
                {
                    walk.retreat();
                }

                /// @brief Returns false.
                bool contiguous_rows() const
                {
                    return false;
                }

                /// @brief Returns true.
                bool contiguous_columns() const
                {
                    return true;
                }

                /// @brief Returns true.
                bool conjugated() const
                {
                    return true;
                }
            };
        } // namespace

        TEST(Small_UnitDiagonal, TheDiagonalReadsOneAndLoadsNothing)
        {
            int reads = 0;
            const std::vector<double> p(9, 0.0);
            const Kernels::UnitDiagonal<CountingBrick> brick{CountingBrick{&reads}};

            EXPECT_EQ(brick.at(p.data(), 2, 2), 1.0);
            EXPECT_EQ(brick.at(p.data(), 0, 0, Kernels::RowCursor{}), 1.0);
            EXPECT_EQ(reads, 0);
        }

        TEST(Small_UnitDiagonal, AnElementOffTheDiagonalIsReadFromTheWrappedBrick)
        {
            int reads = 0;
            const std::vector<double> p(9, 0.0);
            const Kernels::UnitDiagonal<CountingBrick> brick{CountingBrick{&reads}};

            EXPECT_EQ(brick.at(p.data(), 1, 2), 7.0);
            EXPECT_EQ(brick.at(p.data(), 2, 1, Kernels::RowCursor{}), 7.0);
            EXPECT_EQ(reads, 2);
        }

        TEST(Small_UnitDiagonal, AStoredNanOnTheDiagonalNeverShows)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();
            const std::vector<double> p = {nan, 2, 3, 4, nan, 6, 7, 8, nan};
            const Kernels::UnitDiagonal<Kernels::DenseBrick> brick{
                Kernels::DenseBrick{Kernels::OperandAccess{3, 1, false}}};

            EXPECT_EQ(brick.at(p.data(), 0, 0), 1.0);
            EXPECT_EQ(brick.at(p.data(), 1, 1), 1.0);
            EXPECT_EQ(brick.at(p.data(), 2, 2), 1.0);
            EXPECT_EQ(brick.at(p.data(), 1, 0), 4.0);
        }

        TEST(Small_UnitDiagonal, WalkingARowReadsOneAtTheDiagonalAndTheStoredElementsAroundIt)
        {
            const std::vector<double> p = {50, 2, 3, 4, 50, 6, 7, 8, 50};
            const Kernels::UnitDiagonal<Kernels::DenseBrick> brick{
                Kernels::DenseBrick{Kernels::OperandAccess{3, 1, false}}};
            Kernels::RowSpan<Kernels::RowCursor> span = brick.window(1, 3);

            EXPECT_EQ(brick.at(p.data(), 1, 0, span.cursor), 4.0);
            brick.advance(span.cursor, 1, 0);
            EXPECT_EQ(brick.at(p.data(), 1, 1, span.cursor), 1.0);
            brick.advance(span.cursor, 1, 1);
            EXPECT_EQ(brick.at(p.data(), 1, 2, span.cursor), 6.0);
            brick.retreat(span.cursor, 1, 2);
            EXPECT_EQ(brick.at(p.data(), 1, 1, span.cursor), 1.0);
        }

        TEST(Small_UnitDiagonal, AComplexDiagonalReadsOnePlusZeroI)
        {
            const std::vector<Complex> p = {Complex(5, 6), Complex(1, 2), Complex(3, 4),
                                            Complex(7, 8)};
            const Kernels::UnitDiagonal<Kernels::DenseBrick> brick{
                Kernels::DenseBrick{Kernels::OperandAccess{2, 1, true}}};

            EXPECT_EQ(brick.at(p.data(), 0, 0), Complex(1, 0));
            EXPECT_EQ(brick.at(p.data(), 1, 1), Complex(1, 0));
            EXPECT_EQ(brick.at(p.data(), 0, 1), Complex(1, -2));
        }

        TEST(Small_UnitDiagonal, TheWindowIsTheWrappedBricksAndKeepsTheDiagonalColumn)
        {
            const Kernels::UnitDiagonal<Kernels::BandBrick> brick{Kernels::BandBrick{
                Kernels::band_access(Core::Layout::ColumnMajor, Core::Transpose::NoTrans, 1, 2, 4)}};

            EXPECT_EQ(brick.window(0, 4).first, 0);
            EXPECT_EQ(brick.window(0, 4).count, 3);
            EXPECT_EQ(brick.window(3, 4).first, 2);
            EXPECT_EQ(brick.window(3, 4).count, 2);
        }

        TEST(Small_UnitDiagonal, IsNeitherStridedNorWritableWhateverTheWrappedBrickIs)
        {
            EXPECT_TRUE(CountingBrick::K_STRIDED);
            EXPECT_TRUE(CountingBrick::K_WRITABLE);
            EXPECT_FALSE(Kernels::UnitDiagonal<CountingBrick>::K_STRIDED);
            EXPECT_FALSE(Kernels::UnitDiagonal<CountingBrick>::K_WRITABLE);
            EXPECT_TRUE(Kernels::UnitDiagonal<CountingBrick>::K_HAS_CURSOR);
        }

        TEST(Small_UnitDiagonal, TheStorageQueriesAreTheWrappedBricks)
        {
            int reads = 0;
            const Kernels::UnitDiagonal<CountingBrick> brick{CountingBrick{&reads}};

            EXPECT_FALSE(brick.contiguous_rows());
            EXPECT_TRUE(brick.contiguous_columns());
            EXPECT_TRUE(brick.conjugated());
        }

        /// @brief Tests that the transpose reads the mirrored element and keeps its unit diagonal.
        TEST(Small_UnitDiagonal, TheTransposeReadsTheMirroredElementAndKeepsTheUnitDiagonal)
        {
            const std::vector<double> stored{2.0, 3.0, 5.0, 7.0};
            const Kernels::UnitDiagonal<Kernels::DenseBrick> brick{
                Kernels::DenseBrick{Kernels::OperandAccess{2, 1, false}}};

            EXPECT_EQ(brick.transposed().at(stored.data(), 1, 0), 3.0);
            EXPECT_EQ(brick.transposed().at(stored.data(), 1, 1), 1.0);
        }
    } // namespace Test
} // namespace SushiBLAS
