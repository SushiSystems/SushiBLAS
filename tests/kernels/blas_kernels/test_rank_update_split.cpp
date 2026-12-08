/**************************************************************************/
/* test_rank_update_split.cpp                                             */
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
 * @file test_rank_update_split.cpp
 * @brief Tests rank_update_split_of on hand-worked dense and lower triangle rank updates.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/panel_map.hpp>
#include <SushiRuntime/machine/split_part.hpp>
#include <SushiRuntime/machine/whole_map.hpp>
#include <SushiRuntime/machine/windowed_band_map.hpp>

#include <SushiBLAS/launch/split_maps.hpp>
#include <SushiBLAS/blas_kernels/rank_update_split.hpp>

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

            /** @brief Returns the split of a 4 x 3 row-major GER, three operations a cell. */
            [[nodiscard]] SushiRuntime::NodeSplit row_major_split()
            {
                return Kernels::rank_update_split_of(
                    Kernels::general_rank_update_shape(4, 3, true, K_DENSE_A, K_X, K_Y, 3));
            }

            /** @brief Returns the split of SYR on the lower triangle of a row-major 4 x 4 A, two operations a cell. */
            [[nodiscard]] SushiRuntime::NodeSplit lower_split()
            {
                return Kernels::rank_update_split_of(Kernels::lower_rank_update_shape(
                    4, true, Launch::MatrixPlace{0, 0, 8, 4, true}, {Kernels::VectorPlace{1, 0, 8, 1}},
                    2));
            }
        } // namespace

        /** @brief Tests that the axis is the rows of A, cut on any row, and that the parts join nothing. */
        TEST(Small_RankUpdateSplit, TheAxisIsTheRowsOfA)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            EXPECT_EQ(split.axis, std::uint32_t{0});
            EXPECT_EQ(split.extent, std::uint64_t{4});
            EXPECT_EQ(split.grain, std::uint64_t{1});
            EXPECT_EQ(split.join, SushiRuntime::SplitJoin{});
        }

        /** @brief Tests that a part of a row-major A reads and writes its own lines of three elements. */
        TEST(Small_RankUpdateSplit, ARowMajorPartReadsAndWritesItsLines)
        {
            const SushiRuntime::NodeSplit split = row_major_split();
            const SushiRuntime::OperandMap a{0, {SushiRuntime::WindowedBandMap{16, 40, 24}}};

            ASSERT_EQ(split.reads.size(), std::size_t{3});
            EXPECT_EQ(split.reads[0], a);
            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_EQ(split.writes[0], a);
        }

        /** @brief Tests that a part of a column-major A touches its rows of each of the three columns, six apart. */
        TEST(Small_RankUpdateSplit, AColumnMajorPartTouchesAPanel)
        {
            const SushiRuntime::NodeSplit split = Kernels::rank_update_split_of(
                Kernels::general_rank_update_shape(4, 3, false, Launch::MatrixPlace{0, 16, 8, 6, true},
                                                   K_X, K_Y, 3));
            const SushiRuntime::OperandMap a{0, {SushiRuntime::PanelMap{16, 8, 48, 3}}};

            EXPECT_EQ(split.reads[0], a);
            EXPECT_EQ(split.writes[0], a);
        }

        /** @brief Tests that a GER part reads the band of x its rows index, every second element. */
        TEST(Small_RankUpdateSplit, AGerPartReadsItsBandOfX)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            EXPECT_EQ(split.reads[1], (SushiRuntime::OperandMap{1, {SushiRuntime::WindowedBandMap{0, 16, 8}}}));
        }

        /** @brief Tests that every GER part reads y whole: three entries from byte 8. */
        TEST(Small_RankUpdateSplit, EveryGerPartReadsYWhole)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            EXPECT_EQ(split.reads[2], (SushiRuntime::OperandMap{2, {SushiRuntime::WholeMap{32}}}));
        }

        /** @brief Tests the cost of a dense row: 3 * 3 operations, 3 cells read and written and one entry of x; y once. */
        TEST(Small_RankUpdateSplit, ADenseRowCostsItsCellsAndYIsReadOnce)
        {
            const SushiRuntime::NodeSplit split = row_major_split();

            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{9});
            EXPECT_EQ(split.cost.operations.slope, std::uint64_t{0});
            EXPECT_EQ(split.cost.bytes.linear, std::uint64_t{3 * 16 + 8});
            EXPECT_EQ(split.cost.bytes.slope, std::uint64_t{0});
            EXPECT_EQ(split.cost.bytes.fixed, std::uint64_t{3 * 8});
        }

        /** @brief Tests that every part of a triangle reads x whole and its own lines of A. */
        TEST(Small_RankUpdateSplit, ATrianglePartReadsXWhole)
        {
            const SushiRuntime::NodeSplit split = lower_split();

            ASSERT_EQ(split.reads.size(), std::size_t{2});
            EXPECT_EQ(split.reads[0], (SushiRuntime::OperandMap{0, {SushiRuntime::WindowedBandMap{0, 32, 32}}}));
            EXPECT_EQ(split.reads[1], (SushiRuntime::OperandMap{1, {SushiRuntime::WholeMap{32}}}));
        }

        /**
         * @brief Tests the trapezoid cost of the lower triangle of order 4, row u holding u + 1
         *        cells at two operations each: rows [0, 3) cost 2 * (1 + 2 + 3) = 12 and row 3
         *        costs 2 * 4 = 8, while the middle cut gives [0, 2) 2 * (1 + 2) = 6 and [2, 4)
         *        2 * (3 + 4) = 14, so the balanced cut of two parts is row 3, not the middle row.
         */
        TEST(Small_RankUpdateSplit, TheBalancedCutOfALowerTriangleIsNotTheMiddleRow)
        {
            const SushiRuntime::NodeSplit split = lower_split();

            EXPECT_EQ(split.cost.operations_of(SushiRuntime::SplitPart{0, 0, 3}), std::uint64_t{12});
            EXPECT_EQ(split.cost.operations_of(SushiRuntime::SplitPart{0, 3, 4}), std::uint64_t{8});
            EXPECT_EQ(split.cost.operations_of(SushiRuntime::SplitPart{0, 0, 2}), std::uint64_t{6});
            EXPECT_EQ(split.cost.operations_of(SushiRuntime::SplitPart{0, 2, 4}), std::uint64_t{14});
            EXPECT_EQ(split.cost.operations_of(SushiRuntime::SplitPart{0, 0, 4}), std::uint64_t{20});
        }

        /** @brief Tests the bytes of a triangle part: 16 a cell read and written, x once: rows [0, 3) move 6 * 16 + 32. */
        TEST(Small_RankUpdateSplit, ATrianglePartMovesItsCellsAndXOnce)
        {
            const SushiRuntime::NodeSplit split = lower_split();

            EXPECT_EQ(split.cost.bytes_of(SushiRuntime::SplitPart{0, 0, 3}), std::uint64_t{6 * 16 + 32});
        }
    } // namespace Test
} // namespace SushiBLAS
