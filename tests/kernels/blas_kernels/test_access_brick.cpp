/**************************************************************************/
/* test_access_brick.cpp                                                  */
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
 * @file test_access_brick.cpp
 * @brief Tests that AccessBrick gives each row the columns its addressing stores, clamps an empty window to count zero, and exists as a triangle query only for a triangle addressing.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>
#include <SushiBLAS/blas_seam_kernels/row_cursor.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Is false unless Brick answers stores_upper().
            template<typename Brick, typename = void>
            struct AnswersStoresUpper : std::false_type
            {

            };

            /// @brief Is true when Brick answers stores_upper().
            template<typename Brick>
            struct AnswersStoresUpper<
                Brick, std::void_t<decltype(std::declval<const Brick&>().stores_upper())>>
                : std::true_type
            {

            };
        } // namespace

        TEST(Small_AccessBrick, EveryBrickIsWalkedByARowCursorAndIsWritable)
        {
            EXPECT_TRUE((std::is_same<Kernels::DenseBrick::Cursor, Kernels::RowCursor>::value));
            EXPECT_TRUE((std::is_same<Kernels::BandBrick::Cursor, Kernels::RowCursor>::value));
            EXPECT_TRUE((std::is_same<Kernels::PackedBrick::Cursor, Kernels::RowCursor>::value));
            EXPECT_TRUE(Kernels::DenseBrick::K_HAS_CURSOR);
            EXPECT_TRUE(Kernels::BandBrick::K_WRITABLE);
            EXPECT_TRUE(Kernels::PackedBrick::K_WRITABLE);
        }

        TEST(Small_AccessBrick, IsStridedWhereTheCapabilitiesOfItsAddressingSaySo)
        {
            EXPECT_TRUE(Kernels::DenseBrick::K_STRIDED);
            EXPECT_TRUE(Kernels::BandBrick::K_STRIDED);
            EXPECT_FALSE(Kernels::PackedBrick::K_STRIDED);
        }

        TEST(Small_AccessBrick, ADenseWindowIsTheWholeRow)
        {
            const Kernels::DenseBrick brick{Kernels::OperandAccess{5, 1, false}};

            EXPECT_EQ(brick.window(0, 5).first, 0);
            EXPECT_EQ(brick.window(0, 5).count, 5);
            EXPECT_EQ(brick.window(3, 5).first, 0);
            EXPECT_EQ(brick.window(3, 5).count, 5);
        }

        TEST(Small_AccessBrick, ABandWindowIsTheStoredBandOfTheRow)
        {
            const Kernels::BandBrick brick{Kernels::band_access(
                Core::Layout::ColumnMajor, Core::Transpose::NoTrans, 1, 2, 4)};

            EXPECT_EQ(brick.window(0, 6).first, 0);
            EXPECT_EQ(brick.window(0, 6).count, 3);
            EXPECT_EQ(brick.window(3, 6).first, 2);
            EXPECT_EQ(brick.window(3, 6).count, 4);
            EXPECT_EQ(brick.window(5, 6).first, 4);
            EXPECT_EQ(brick.window(5, 6).count, 2);
        }

        TEST(Small_AccessBrick, AWindowThatStoresNothingHasCountZero)
        {
            // A diagonal band of five rows over two columns: row 4 starts at column 4, past the end.
            const Kernels::BandBrick brick{Kernels::band_access(
                Core::Layout::ColumnMajor, Core::Transpose::NoTrans, 0, 0, 1)};

            const Kernels::RowSpan<Kernels::RowCursor> span = brick.window(4, 2);

            EXPECT_EQ(span.first, 4);
            EXPECT_EQ(span.count, 0);
            EXPECT_EQ(span.last(), 4);
        }

        TEST(Small_AccessBrick, APackedWindowIsThePartOfTheRowInsideTheTriangle)
        {
            const Kernels::PackedBrick lower{Kernels::packed_access(
                Core::Layout::RowMajor, Core::Uplo::Lower, Core::Transpose::NoTrans, 4)};
            const Kernels::PackedBrick upper{Kernels::packed_access(
                Core::Layout::RowMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 4)};

            EXPECT_EQ(lower.window(2, 4).first, 0);
            EXPECT_EQ(lower.window(2, 4).count, 3);
            EXPECT_EQ(upper.window(2, 4).first, 2);
            EXPECT_EQ(upper.window(2, 4).count, 2);
        }

        TEST(Small_AccessBrick, TheCursorOfAWindowStandsOnItsFirstColumn)
        {
            // The upper triangle of a 3 x 3 matrix by columns: [1 2 3; _ 5 6; _ _ 9].
            const std::vector<double> p = {1, 2, 5, 3, 6, 9};
            const Kernels::PackedBrick brick{Kernels::packed_access(
                Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 3)};

            const Kernels::RowSpan<Kernels::RowCursor> span = brick.window(1, 3);

            EXPECT_EQ(span.first, 1);
            EXPECT_EQ(brick.at(p.data(), 1, span.first, span.cursor), 5.0);
        }

        TEST(Small_AccessBrick, OnlyAnAddressingThatStoresATriangleAnswersStoresUpper)
        {
            EXPECT_FALSE(AnswersStoresUpper<Kernels::DenseBrick>::value);
            EXPECT_TRUE(AnswersStoresUpper<Kernels::BandBrick>::value);
            EXPECT_TRUE(AnswersStoresUpper<Kernels::PackedBrick>::value);
        }

        TEST(Small_AccessBrick, TransposedIsTheBrickOfTheTransposeWithTheSameConjugation)
        {
            const std::vector<double> p = {1, 2, 3, 4, 5, 6};
            const Kernels::DenseBrick brick{Kernels::OperandAccess{3, 1, true}};

            const Kernels::DenseBrick transposed = brick.transposed();

            EXPECT_EQ(transposed.at(p.data(), 2, 1), 6.0);
            EXPECT_EQ(transposed.at(p.data(), 0, 1), 4.0);
            EXPECT_TRUE(transposed.conjugated());
        }
    } // namespace Test
} // namespace SushiBLAS
