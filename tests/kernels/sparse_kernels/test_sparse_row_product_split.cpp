/**************************************************************************/
/* test_sparse_row_product_split.cpp                                      */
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
 * @file test_sparse_row_product_split.cpp
 * @brief Tests sparse_row_product_split_of on hand-worked SpMV and SpMM products.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/panel_map.hpp>
#include <SushiRuntime/machine/split_join.hpp>
#include <SushiRuntime/machine/whole_map.hpp>
#include <SushiRuntime/machine/windowed_band_map.hpp>

#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_kernels/row_product_split.hpp>
#include <SushiBLAS/sparse_kernels/sparse_row_product_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief INT32 row offsets in slot 0 from byte 0.
            const Kernels::ArrayPlace K_OFFSETS{0, 0, 4};

            /// @brief INT32 column indices in slot 1 from byte 8.
            const Kernels::ArrayPlace K_INDICES{1, 8, 4};

            /// @brief Double values in slot 2 from byte 16.
            const Kernels::ArrayPlace K_VALUES{2, 16, 8};

            /** @brief Returns the split of SpMV over a 4 x 3 A of 6 entries, contiguous x and y every second element. */
            [[nodiscard]] SushiRuntime::NodeSplit vector_split(bool reads_y)
            {
                return Kernels::sparse_row_product_split_of(Kernels::sparse_vector_product_shape(
                    4, 3, 6, K_OFFSETS, K_INDICES, K_VALUES, Kernels::VectorPlace{3, 0, 8, 1},
                    Kernels::VectorPlace{4, 8, 8, 2}, reads_y));
            }

            /** @brief Returns the split of SpMM over the same A with 2 columns of B and C, ldb 5 and ldc 6. */
            [[nodiscard]] SushiRuntime::NodeSplit matrix_split(bool row_major)
            {
                return Kernels::sparse_row_product_split_of(Kernels::sparse_matrix_product_shape(
                    4, 3, 6, 2, row_major, K_OFFSETS, K_INDICES, K_VALUES,
                    Launch::MatrixPlace{3, 0, 8, 5, true}, Launch::MatrixPlace{4, 0, 8, 6, true}, false));
            }
        } // namespace

        /** @brief Tests that the axis is the rows of the result, cut on any row and joined by nothing. */
        TEST(Small_SparseRowProductSplit, TheAxisIsTheRowsOfTheResult)
        {
            const SushiRuntime::NodeSplit split = vector_split(true);

            EXPECT_EQ(split.axis, std::uint32_t{0});
            EXPECT_EQ(split.extent, std::uint64_t{4});
            EXPECT_EQ(split.grain, std::uint64_t{1});
            EXPECT_EQ(split.join.kind, SushiRuntime::JoinKind::None);
        }

        /** @brief Tests that a part reads the row offsets of its rows plus one: a window of two per row. */
        TEST(Small_SparseRowProductSplit, APartReadsItsRowOffsetsPlusOne)
        {
            const SushiRuntime::NodeSplit split = vector_split(true);

            ASSERT_EQ(split.reads.size(), std::size_t{5});
            EXPECT_EQ(split.reads[0], (SushiRuntime::OperandMap{0, {SushiRuntime::WindowedBandMap{0, 4, 8}}}));
        }

        /** @brief Tests that every part reads the indices and the values whole: 6 entries each. */
        TEST(Small_SparseRowProductSplit, EveryPartReadsTheEntryArraysWhole)
        {
            const SushiRuntime::NodeSplit split = vector_split(true);

            EXPECT_EQ(split.reads[1], (SushiRuntime::OperandMap{1, {SushiRuntime::WholeMap{8 + 6 * 4}}}));
            EXPECT_EQ(split.reads[2], (SushiRuntime::OperandMap{2, {SushiRuntime::WholeMap{16 + 6 * 8}}}));
        }

        /** @brief Tests that every part reads x whole: 3 elements. */
        TEST(Small_SparseRowProductSplit, EveryPartReadsXWhole)
        {
            const SushiRuntime::NodeSplit split = vector_split(true);

            EXPECT_EQ(split.reads[3], (SushiRuntime::OperandMap{3, {SushiRuntime::WholeMap{3 * 8}}}));
        }

        /** @brief Tests that a part reads and writes its own entries of y, 16 bytes apart. */
        TEST(Small_SparseRowProductSplit, APartReadsAndWritesItsEntriesOfY)
        {
            const SushiRuntime::NodeSplit split = vector_split(true);
            const SushiRuntime::OperandMap y{4, {SushiRuntime::WindowedBandMap{8, 16, 8}}};

            EXPECT_EQ(split.reads[4], y);
            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_EQ(split.writes[0], y);
        }

        /** @brief Tests that a product that overwrites y does not read it. */
        TEST(Small_SparseRowProductSplit, AnOverwritingProductDoesNotReadY)
        {
            const SushiRuntime::NodeSplit split = vector_split(false);

            EXPECT_EQ(split.reads.size(), std::size_t{4});
        }

        /**
         * @brief Tests the cost of a row of 6 / 4 = 2 entries, rounded up: 4 operations; 2 values,
         *        2 indices, 2 of x, one offset and y read and written; one offset for the whole part.
         */
        TEST(Small_SparseRowProductSplit, ARowCostsTheMeanRowOfEntries)
        {
            const SushiRuntime::NodeSplit split = vector_split(true);

            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{4});
            EXPECT_EQ(split.cost.bytes.linear, std::uint64_t{(2 * (8 + 4)) + (2 * 8) + 4 + (2 * 8)});
            EXPECT_EQ(split.cost.bytes.fixed, std::uint64_t{4});
        }

        /** @brief Tests that the mean row rounds up and that an empty matrix charges nothing. */
        TEST(Small_SparseRowProductSplit, TheMeanRowRoundsUp)
        {
            EXPECT_EQ(Kernels::mean_row_entries(4, 7), std::uint64_t{2});
            EXPECT_EQ(Kernels::mean_row_entries(0, 0), std::uint64_t{0});
        }

        /** @brief Tests that a column-major SpMM reads B whole, 2 lines of 3, and writes a panel of C. */
        TEST(Small_SparseRowProductSplit, AColumnMajorPartReadsBWholeAndWritesAPanelOfC)
        {
            const SushiRuntime::NodeSplit split = matrix_split(false);

            EXPECT_EQ(split.reads[3], (SushiRuntime::OperandMap{3, {SushiRuntime::WholeMap{(5 + 3) * 8}}}));
            EXPECT_EQ(split.writes[0], (SushiRuntime::OperandMap{4, {SushiRuntime::PanelMap{0, 8, 48, 2}}}));
        }

        /** @brief Tests that a row-major SpMM writes its rows of C: 2 elements, 6 apart. */
        TEST(Small_SparseRowProductSplit, ARowMajorPartWritesItsRowsOfC)
        {
            const SushiRuntime::NodeSplit split = matrix_split(true);

            EXPECT_EQ(split.reads[3], (SushiRuntime::OperandMap{3, {SushiRuntime::WholeMap{(2 * 5 + 2) * 8}}}));
            EXPECT_EQ(split.writes[0], (SushiRuntime::OperandMap{4, {SushiRuntime::WindowedBandMap{0, 48, 16}}}));
        }

        /** @brief Tests that a row of SpMM costs its mean entries against every column of B. */
        TEST(Small_SparseRowProductSplit, AnSpmmRowCostsEveryColumnOfB)
        {
            const SushiRuntime::NodeSplit split = matrix_split(true);

            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{2 * 2 * 2});
        }
    } // namespace Test
} // namespace SushiBLAS
