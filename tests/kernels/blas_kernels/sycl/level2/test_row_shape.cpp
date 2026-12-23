/**************************************************************************/
/* test_row_shape.cpp                                                     */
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
 * @file test_row_shape.cpp
 * @brief Tests that choose_row_shape picks the row-product shape from the storage axis, the rows, the columns and the longest window, and that tiled_rows_for sizes TiledRows.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <variant>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level2/row_shape.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tiled_rows.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::SYCL::Detail::GroupRows;
            using Kernels::SYCL::Detail::PaddedGroupRows;
            using Kernels::SYCL::Detail::PerItemRows;
            using Kernels::SYCL::Detail::RowShape;
            using Kernels::SYCL::Detail::RowStorage;
            using Kernels::SYCL::Detail::TiledRows;

            /// @brief Returns a GPU of 80 units, sub-groups of 32 and work-groups up to 1024.
            [[nodiscard]] Device::Profile gpu()
            {
                Device::Profile p;
                p.is_cpu = false;
                p.max_work_group_size = 1024;
                p.sub_group_size = 32;
                p.compute_units = 80;
                return p;
            }

            /// @brief Returns a CPU of 16 threads, sub-groups of 16 and work-groups up to 8192.
            [[nodiscard]] Device::Profile cpu()
            {
                Device::Profile p;
                p.is_cpu = true;
                p.max_work_group_size = 8192;
                p.sub_group_size = 16;
                p.compute_units = 16;
                return p;
            }

            /// @brief Holds one choice the selector is asked for and the shape it must give.
            struct ShapeRow
            {
                const char* name;    /**< What the row checks. */
                Device::Profile p;   /**< The device. */
                RowStorage storage;  /**< The storage axes of the brick. */
                int64_t rows;        /**< Rows of the product. */
                int64_t cols;        /**< Columns of the product. */
                int64_t longest;     /**< Elements of the longest window. */
                std::size_t shape;   /**< The index in RowShape of the shape expected. */
            };

            /// @brief Holds the index in RowShape of PerItemRows.
            constexpr std::size_t K_PER_ITEM = 0;

            /// @brief Holds the index in RowShape of GroupRows.
            constexpr std::size_t K_GROUP = 1;

            /// @brief Holds the index in RowShape of PaddedGroupRows.
            constexpr std::size_t K_PADDED = 2;

            /// @brief Holds the index in RowShape of TiledRows.
            constexpr std::size_t K_TILED = 3;

            /// @brief Holds the bytes of a FLOAT32 element.
            constexpr std::size_t K_FOUR_BYTES = 4;

            /// @brief Holds the bytes of a COMPLEX64 element.
            constexpr std::size_t K_SIXTEEN_BYTES = 16;
        } // namespace

        TEST(Small_ChooseRowShape, TheIndicesNameTheAlternativesOfRowShape)
        {
            EXPECT_EQ(RowShape(PerItemRows{}).index(), K_PER_ITEM);
            EXPECT_EQ(RowShape(GroupRows{}).index(), K_GROUP);
            EXPECT_EQ(RowShape(PaddedGroupRows{}).index(), K_PADDED);
            EXPECT_EQ(RowShape(TiledRows{}).index(), K_TILED);
        }

        TEST(Small_ChooseRowShape, PicksTheShapeFromTheStorageAxisTheRowsAndTheWindow)
        {
            const RowStorage by_rows{true, false};
            const RowStorage by_columns{false, true};
            const RowStorage mirrored{false, false};
            const std::vector<ShapeRow> table{
                {"ContiguousLongRowsTakeAGroup", gpu(), by_rows, 4096, 4096, 4096, K_GROUP},
                {"ContiguousNarrowWindowsTakeAPaddedGroup", gpu(), by_rows, 4096, 100000, 4096,
                 K_PADDED},
                {"ContiguousShortRowsTakeAnItem", gpu(), by_rows, 4096, 4, 4, K_PER_ITEM},
                {"ColumnsWithManyBlocksTakeTiles", gpu(), by_columns, 4096, 4096, 4096, K_TILED},
                {"ColumnsWithFewBlocksOnAGpuTakeAGroup", gpu(), by_columns, 64, 4096, 4096,
                 K_GROUP},
                {"ColumnsWithFewBlocksAndShortRowsTakeTiles", gpu(), by_columns, 64, 4, 4, K_TILED},
                {"ColumnsWithFewBlocksOnACpuTakeTiles", cpu(), by_columns, 64, 20000, 20000,
                 K_TILED},
                {"MirroredLongRowsTakeAGroup", gpu(), mirrored, 4096, 4096, 4096, K_GROUP},
                {"MirroredShortRowsTakeAnItem", gpu(), mirrored, 4096, 4, 4, K_PER_ITEM},
                {"NoRowsTakeAnItem", gpu(), by_columns, 0, 4096, 4096, K_PER_ITEM}};

            for (const ShapeRow& row : table)
                EXPECT_EQ(Kernels::SYCL::Detail::choose_row_shape(row.p, row.storage, row.rows,
                                                                   row.cols, row.longest,
                                                                   K_FOUR_BYTES)
                              .index(),
                          row.shape)
                    << row.name;
        }

        TEST(Small_ChooseRowShape, ATiledChoiceHoldsTheGeometryTiledRowsForGives)
        {
            const RowShape shape = Kernels::SYCL::Detail::choose_row_shape(
                gpu(), RowStorage{false, true}, 4096, 4096, 4096, K_FOUR_BYTES);

            ASSERT_TRUE(std::holds_alternative<TiledRows>(shape));
            EXPECT_EQ(std::get<TiledRows>(shape).lanes, std::size_t{32});
            EXPECT_EQ(std::get<TiledRows>(shape).slices, std::size_t{8});
        }

        TEST(Small_TiledRowsFor, GivesALanePerSubGroupItemAndSlicesUpToTheGroupWidth)
        {
            const TiledRows tiled =
                Kernels::SYCL::Detail::tiled_rows_for(gpu(), 4096, 4096, K_FOUR_BYTES);

            EXPECT_EQ(tiled.lanes, std::size_t{32});
            EXPECT_EQ(tiled.slices, std::size_t{8});
            EXPECT_EQ(tiled.blocks(4096), std::size_t{128});
        }

        TEST(Small_TiledRowsFor, AGpuNarrowsBlocksUntilEachUnitHoldsTwoGroups)
        {
            // 32 lanes give 128 blocks for 80 units; 16 lanes give 256, at least 2 x 80.
            const TiledRows tiled =
                Kernels::SYCL::Detail::tiled_rows_for(gpu(), 4096, 4096, K_SIXTEEN_BYTES);

            EXPECT_EQ(tiled.lanes, std::size_t{16});
            EXPECT_EQ(tiled.slices, std::size_t{16});
        }

        TEST(Small_TiledRowsFor, AGpuKeepsTheWidestLanesWhenEachUnitHoldsTwoGroups)
        {
            // 8192 rows in 32-lane blocks are 256 blocks, at least 2 x 80.
            EXPECT_EQ(
                Kernels::SYCL::Detail::tiled_rows_for(gpu(), 8192, 8192, K_SIXTEEN_BYTES).lanes,
                std::size_t{32});
        }

        TEST(Small_TiledRowsFor, AGpuReadsAWholeLineOfAColumnABlock)
        {
            // 16 lanes of four bytes would give 256 blocks but read 64 bytes of a column.
            EXPECT_EQ(Kernels::SYCL::Detail::tiled_rows_for(gpu(), 4096, 4096, K_FOUR_BYTES).lanes,
                      std::size_t{32});
        }

        TEST(Small_TiledRowsFor, ACpuTakesALanePerSubGroupItem)
        {
            EXPECT_EQ(
                Kernels::SYCL::Detail::tiled_rows_for(cpu(), 4096, 4096, K_SIXTEEN_BYTES).lanes,
                std::size_t{16});
        }

        TEST(Small_TiledRowsFor, GivesNoMoreSlicesThanTheRowHoldsLanesWideRuns)
        {
            EXPECT_EQ(Kernels::SYCL::Detail::tiled_rows_for(gpu(), 4096, 40, K_FOUR_BYTES).slices,
                      std::size_t{2});
            EXPECT_EQ(Kernels::SYCL::Detail::tiled_rows_for(gpu(), 4096, 1, K_FOUR_BYTES).slices,
                      std::size_t{1});
            EXPECT_EQ(Kernels::SYCL::Detail::tiled_rows_for(gpu(), 4096, 0, K_FOUR_BYTES).slices,
                      std::size_t{1});
        }

        TEST(Small_TiledRowsFor, CoversAPartialBlockWithOneMoreGroup)
        {
            const TiledRows tiled{32, 8};

            EXPECT_EQ(tiled.blocks(1), std::size_t{1});
            EXPECT_EQ(tiled.blocks(31), std::size_t{1});
            EXPECT_EQ(tiled.blocks(33), std::size_t{2});
            EXPECT_EQ(tiled.blocks(129), std::size_t{5});
            EXPECT_EQ(tiled.group_size(), std::size_t{256});
        }
    } // namespace Test
} // namespace SushiBLAS
