/**************************************************************************/
/* test_gemm_split_regions.cpp                                            */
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
 * @file test_gemm_split_regions.cpp
 * @brief Tests gemm_split_shape(), where op(A), op(B) and C of a GEMM lie for the product brick's split.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas/gemm_split_regions.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Core::Layout;
            using Core::Transpose;
            using Dispatch::GemmGeometry;

            /** @brief Returns a 6 x 4 by 3 product whose leading dimensions are 7, 9 and 11. */
            [[nodiscard]] GemmGeometry padded_geometry()
            {
                GemmGeometry geometry;
                geometry.m = 6;
                geometry.n = 4;
                geometry.k = 3;
                geometry.a.leading_dimension = 7;
                geometry.b.leading_dimension = 9;
                geometry.c.leading_dimension = 11;
                return geometry;
            }

            /// @brief A in slot 2 at byte 16, B in slot 0, C in slot 1 at byte 8.
            const Dispatch::GemmBindings K_BINDINGS{OperandBinding{2, 16}, OperandBinding{0, 0},
                                                    OperandBinding{1, 8}};
        } // namespace

        /** @brief Tests that the shape places each operand at its slot, offset and leading dimension. */
        TEST(Small_GemmSplitShape, EachOperandKeepsItsSlotOffsetAndLeadingDimension)
        {
            const Kernels::ProductSplitShape shape = Dispatch::gemm_split_shape(
                padded_geometry(), Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, false,
                sizeof(float), K_BINDINGS);

            EXPECT_EQ(shape.a.operand, std::uint32_t{2});
            EXPECT_EQ(shape.a.byte_offset, std::uint64_t{16});
            EXPECT_EQ(shape.a.leading_dimension, int64_t{7});
            EXPECT_EQ(shape.b.operand, std::uint32_t{0});
            EXPECT_EQ(shape.c.operand, std::uint32_t{1});
            EXPECT_EQ(shape.c.byte_offset, std::uint64_t{8});
            EXPECT_EQ(shape.c.element_bytes, std::uint64_t{sizeof(float)});
        }

        /** @brief Tests that a row-major product read as stored steps its rows by the leading dimension. */
        TEST(Small_GemmSplitShape, ARowMajorProductHasRowsAsLines)
        {
            const Kernels::ProductSplitShape shape = Dispatch::gemm_split_shape(
                padded_geometry(), Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, false,
                sizeof(float), K_BINDINGS);

            EXPECT_TRUE(shape.a.rows_are_lines);
            EXPECT_TRUE(shape.b.rows_are_lines);
            EXPECT_TRUE(shape.c.rows_are_lines);
        }

        /** @brief Tests that a transposed A of a row-major product has its rows of op(A) across lines. */
        TEST(Small_GemmSplitShape, ATransposedAOfARowMajorProductHasColumnsAsLines)
        {
            const Kernels::ProductSplitShape shape = Dispatch::gemm_split_shape(
                padded_geometry(), Layout::RowMajor, Transpose::Trans, Transpose::NoTrans, false,
                sizeof(float), K_BINDINGS);

            EXPECT_FALSE(shape.a.rows_are_lines);
            EXPECT_TRUE(shape.b.rows_are_lines);
        }

        /** @brief Tests that a column-major C has its columns as lines. */
        TEST(Small_GemmSplitShape, AColumnMajorCHasColumnsAsLines)
        {
            const Kernels::ProductSplitShape shape = Dispatch::gemm_split_shape(
                padded_geometry(), Layout::ColumnMajor, Transpose::NoTrans, Transpose::NoTrans, false,
                sizeof(float), K_BINDINGS);

            EXPECT_FALSE(shape.c.rows_are_lines);
        }

        /** @brief Tests that the shape reads C exactly when the GEMM says it does. */
        TEST(Small_GemmSplitShape, TheShapeReadsCWhenTheGemmDoes)
        {
            const Kernels::ProductSplitShape shape = Dispatch::gemm_split_shape(
                padded_geometry(), Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, true,
                sizeof(float), K_BINDINGS);

            EXPECT_TRUE(shape.reads_c);
        }
    } // namespace Test
} // namespace SushiBLAS
