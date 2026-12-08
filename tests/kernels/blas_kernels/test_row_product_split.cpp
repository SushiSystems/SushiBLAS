/**************************************************************************/
/* test_row_product_split.cpp                                             */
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
 * @file test_row_product_split.cpp
 * @brief Tests row_product_split_of on hand-worked dense, band and mirrored products.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/band_map.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/whole_map.hpp>
#include <SushiRuntime/machine/windowed_band_map.hpp>

#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief A double matrix in slot 0 from byte 16, five elements between lines.
            const Launch::MatrixPlace K_DENSE_A{0, 16, 8, 5, true};

            /// @brief A double x in slot 1 from byte 0, every second element.
            const Kernels::VectorPlace K_X{1, 0, 8, 2};

            /// @brief A double y in slot 2 from byte 8, contiguous.
            const Kernels::VectorPlace K_Y{2, 8, 8, 1};

            /** @brief Returns the split of a 4 x 3 row-major GEMV that reads y. */
            [[nodiscard]] SushiRuntime::NodeSplit row_major_split()
            {
                return Kernels::row_product_split_of(
                    Kernels::dense_row_product_shape(4, 3, true, false, K_DENSE_A, K_X, K_Y, true));
            }
        } // namespace

        /** @brief Tests that the axis is the rows of y, cut on any row. */
        TEST(Small_RowProductSplit, TheAxisIsTheRowsOfY)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            EXPECT_EQ(split.axis, std::uint32_t{0});
            EXPECT_EQ(split.extent, std::uint64_t{4});
            EXPECT_EQ(split.grain, std::uint64_t{1});
        }

        /** @brief Tests that a part of a row-major A reads its own lines of three elements. */
        TEST(Small_RowProductSplit, ARowMajorPartReadsItsLines)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            ASSERT_EQ(split.reads.size(), std::size_t{3});
            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WindowedBandMap{16, 40, 24}}}));
        }

        /** @brief Tests that every part reads x whole: (3 - 1) * 2 + 1 elements. */
        TEST(Small_RowProductSplit, EveryPartReadsXWhole)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            EXPECT_EQ(split.reads[1], (SushiRuntime::OperandMap{1, {SushiRuntime::WholeMap{40}}}));
        }

        /** @brief Tests that a part reads and writes its own entries of y. */
        TEST(Small_RowProductSplit, APartReadsAndWritesItsEntriesOfY)
        {
            const SushiRuntime::NodeSplit split = row_major_split();
            const SushiRuntime::OperandMap y{2, {SushiRuntime::BandMap{8, 8}}};

            EXPECT_EQ(split.reads[2], y);
            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_EQ(split.writes[0], y);
        }

        /** @brief Tests that a product that overwrites y does not read it. */
        TEST(Small_RowProductSplit, AnOverwritingProductDoesNotReadY)
        {
            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::dense_row_product_shape(4, 3, true, false, K_DENSE_A, K_X, K_Y, false));

            EXPECT_EQ(split.reads.size(), std::size_t{2});
            EXPECT_EQ(split.cost.bytes.linear, std::uint64_t{(3 + 1) * 8});
        }

        /** @brief Tests the cost of a row: 2 * 3 operations, 3 terms and y read and written; x once. */
        TEST(Small_RowProductSplit, ARowCostsItsTermsAndXIsReadOnce)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{6});
            EXPECT_EQ(split.cost.operations.fixed, std::uint64_t{0});
            EXPECT_EQ(split.cost.bytes.linear, std::uint64_t{(3 + 2) * 8});
            EXPECT_EQ(split.cost.bytes.fixed, std::uint64_t{3 * 8});
        }

        /** @brief Tests that a column-major A not transposed is read whole: 3 lines of 4, 6 apart. */
        TEST(Small_RowProductSplit, AColumnMajorPartReadsAWhole)
        {
            const Launch::MatrixPlace a{0, 16, 8, 6, true};

            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::dense_row_product_shape(4, 3, false, false, a, K_X, K_Y, true));

            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WholeMap{16 + (2 * 6 + 4) * 8}}}));
        }

        /** @brief Tests that a transposed column-major A is read by its lines. */
        TEST(Small_RowProductSplit, ATransposedColumnMajorPartReadsItsLines)
        {
            const Launch::MatrixPlace a{0, 0, 8, 6, true};

            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::dense_row_product_shape(3, 4, false, true, a, K_X, K_Y, true));

            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WindowedBandMap{0, 48, 32}}}));
        }

        /**
         * @brief Tests that a row-major band of one sub- and one superdiagonal reads its lines of
         *        three elements and costs three terms a row.
         */
        TEST(Small_RowProductSplit, ARowMajorBandPartReadsItsStoredLines)
        {
            const Launch::MatrixPlace a{0, 0, 4, 4, true};
            const Kernels::VectorPlace x{1, 0, 4, 1};
            const Kernels::VectorPlace y{2, 0, 4, 1};

            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::band_row_product_shape(5, 5, 1, 1, true, false, a, x, y, false));

            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WindowedBandMap{0, 16, 12}}}));
            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{6});
        }

        /** @brief Tests that a column-major band not transposed is read whole: 5 lines of 3, 4 apart. */
        TEST(Small_RowProductSplit, AColumnMajorBandPartReadsAWhole)
        {
            const Launch::MatrixPlace a{0, 0, 4, 4, true};
            const Kernels::VectorPlace x{1, 0, 4, 1};
            const Kernels::VectorPlace y{2, 0, 4, 1};

            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::band_row_product_shape(5, 5, 1, 1, false, false, a, x, y, false));

            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WholeMap{(4 * 4 + 3) * 4}}}));
        }

        /**
         * @brief Tests that a mirrored dense A of order 4 is read whole, 4 lines of 4, 5 apart,
         *        while each part writes its own entries of y and costs 4 terms a row.
         */
        TEST(Small_RowProductSplit, AMirroredDensePartReadsAWhole)
        {
            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::mirrored_row_product_shape(4, 4, K_DENSE_A, 4, 4, K_X, K_Y, false));

            EXPECT_EQ(split.extent, std::uint64_t{4});
            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WholeMap{16 + (3 * 5 + 4) * 8}}}));
            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_EQ(split.writes[0], (SushiRuntime::OperandMap{2, {SushiRuntime::BandMap{8, 8}}}));
            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{8});
        }

        /** @brief Tests that a packed triangle of order 4 is read whole: one run of 10 elements. */
        TEST(Small_RowProductSplit, AMirroredPackedPartReadsTheRunWhole)
        {
            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::mirrored_row_product_shape(4, 4, K_DENSE_A, 1, 10, K_X, K_Y, false));

            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WholeMap{16 + 10 * 8}}}));
        }

        /**
         * @brief Tests that a mirrored band of order 5 and one off-diagonal is read whole, 5 lines
         *        of 2, 3 apart, and costs min(5, 3) terms a row.
         */
        TEST(Small_RowProductSplit, AMirroredBandPartReadsAWholeAndCostsItsBand)
        {
            const Launch::MatrixPlace a{0, 0, 4, 3, true};
            const Kernels::VectorPlace x{1, 0, 4, 1};
            const Kernels::VectorPlace y{2, 0, 4, 1};

            const SushiRuntime::NodeSplit split = Kernels::row_product_split_of(
                Kernels::mirrored_row_product_shape(5, 3, a, 5, 2, x, y, false));

            EXPECT_EQ(split.reads[0],
                      (SushiRuntime::OperandMap{0, {SushiRuntime::WholeMap{(4 * 3 + 2) * 4}}}));
            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{6});
        }
    } // namespace Test
} // namespace SushiBLAS
