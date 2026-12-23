/**************************************************************************/
/* test_gemm_depth_split_plan.cpp                                         */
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
 * @file test_gemm_depth_split_plan.cpp
 * @brief Tests the geometry and the plan of the depth-split GEMM against hand-worked values on hand-built device profiles.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_split_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::DepthSplitPlan;
            using Kernels::GemmDepthSplitTile;
            using Kernels::GemmTileRole;

            /** @brief Holds a FLOAT32 product timed on an RTX 3080 Ti on 2026-12-23. */
            struct TimedProduct
            {
                const char* name;  /**< The name of the test case. */
                int64_t m;         /**< Rows of C. */
                int64_t n;         /**< Columns of C. */
                int64_t k;         /**< The summed extent. */
                GemmTileRole tile; /**< The tile the product launches when it is not split. */
                double split_ms;   /**< The time of the depth split. */
                double tiled_ms;   /**< The time of that tile. */
            };

            /** @brief Names the suite of the timed products. */
            class Small_GemmDepthSplitTimed : public ::testing::TestWithParam<TimedProduct>
            {

            };

            /// @brief Rows and columns of the products: one 64 x 64 tile of C.
            constexpr int64_t K_EXTENT = 64;

            /// @brief A summed extent deep enough for every work-item of a 256-wide group.
            constexpr int64_t K_DEEP = 100000;

            /// @brief The work-group width of the profiles below: their largest group, a power of two.
            constexpr std::size_t K_WIDTH = 256;

            /** @brief Returns a GPU profile with a 256-item group limit and the given compute units. */
            [[nodiscard]] Device::Profile gpu_with(std::size_t units)
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.compute_units = units;
                p.local_mem_bytes = 48 * 1024;
                p.local_mem_per_compute_unit = 100 * 1024;
                p.max_work_group_size = K_WIDTH;
                p.sub_group_size = 32;
                return p;
            }

            /** @brief Returns the 64 x 64 tile the product would otherwise launch with. */
            [[nodiscard]] Kernels::GemmTileTraits one_tile()
            {
                Kernels::GemmTileTraits tiled;
                tiled.block_m = K_EXTENT;
                tiled.block_n = K_EXTENT;
                return tiled;
            }

            /** @brief Returns the plan of a 64 x 64 product of float with k summed terms. */
            [[nodiscard]] DepthSplitPlan plan_on(const Device::Profile& profile, int64_t k,
                                                 bool b_rows_contiguous)
            {
                return Kernels::plan_depth_split<float>(profile, K_EXTENT, K_EXTENT, k, 1,
                                                        b_rows_contiguous, one_tile());
            }
        } // namespace

        TEST(Small_GemmDepthSplitPlan, AFloatWorkItemAccumulatesAFourByFourBlock)
        {
            // The 64-byte budget holds 16 floats: 4 x 4.
            EXPECT_EQ(GemmDepthSplitTile<float>::K_ITEM_ROWS, 4);
            EXPECT_EQ(GemmDepthSplitTile<float>::K_ITEM_COLS, 4);
            EXPECT_EQ(GemmDepthSplitTile<float>::K_BLOCK_ITEMS, 16);
        }

        TEST(Small_GemmDepthSplitPlan, ADoubleWorkItemAccumulatesATwoByTwoBlock)
        {
            // The 64-byte budget holds 8 doubles: 2 x 2, as 4 x 4 would take 128 bytes.
            EXPECT_EQ(GemmDepthSplitTile<double>::K_ITEM_ROWS, 2);
            EXPECT_EQ(GemmDepthSplitTile<double>::K_ITEM_COLS, 2);
            EXPECT_EQ(GemmDepthSplitTile<double>::K_BLOCK_ITEMS, 4);
        }

        TEST(Small_GemmDepthSplitPlan, AGroupOf256FloatItemsNeeds16384BytesOfLocalMemory)
        {
            // 256 items * 16 floats * 4 bytes.
            EXPECT_EQ(GemmDepthSplitTile<float>::local_mem_bytes(256), std::size_t{16384});
        }

        TEST(Small_GemmDepthSplitPlan, AGroupOf8DoubleItemsNeeds256BytesOfLocalMemory)
        {
            // 8 items * 4 doubles * 8 bytes.
            EXPECT_EQ(GemmDepthSplitTile<double>::local_mem_bytes(8), std::size_t{256});
        }

        TEST(Small_GemmDepthSplitPlan, TheDepthLanesAreTheWidthDividedByTheColumnLanes)
        {
            const DepthSplitPlan plan{256, 4};

            EXPECT_EQ(plan.depth_lanes(), std::size_t{64});
        }

        TEST(Small_GemmDepthSplitPlan, ADeviceWhoseLocalMemoryCannotHoldAGroupKeepsTheTiledLaunch)
        {
            Device::Profile profile = gpu_with(80);
            // One byte short of the 16384 bytes of a 256-item group.
            profile.local_mem_bytes = 16383;

            EXPECT_EQ(plan_on(profile, K_DEEP, false).width, std::size_t{0});
        }

        TEST(Small_GemmDepthSplitPlan, ASumOneStepShortOf16PerWorkItemKeepsTheTiledLaunch)
        {
            // 256 items * 16 steps = 4096; 4095 leaves one item with 15.
            EXPECT_EQ(plan_on(gpu_with(80), 4095, false).width, std::size_t{0});
        }

        TEST(Small_GemmDepthSplitPlan, ASumOf16StepsPerWorkItemTakesTheFullWidth)
        {
            EXPECT_EQ(plan_on(gpu_with(80), 4096, false).width, K_WIDTH);
        }

        TEST(Small_GemmDepthSplitPlan, AGroupLimitBelowAPowerOfTwoRoundsTheWidthDown)
        {
            Device::Profile profile = gpu_with(80);
            // The largest whole sub-group multiple under 100 is 96; the power of two below is 64.
            profile.max_work_group_size = 100;

            EXPECT_EQ(plan_on(profile, K_DEEP, false).width, std::size_t{64});
        }

        TEST(Small_GemmDepthSplitPlan, ARowOfBThatIsNotContiguousGetsOneColumnLane)
        {
            const DepthSplitPlan plan = plan_on(gpu_with(80), K_DEEP, false);

            EXPECT_EQ(plan.column_lanes, std::size_t{1});
            EXPECT_EQ(plan.depth_lanes(), K_WIDTH);
        }

        TEST(Small_GemmDepthSplitPlan, ColumnLanesDoubleWhileEveryComputeUnitKeepsAGroup)
        {
            // 16 row blocks: two lanes give 16 * 8 = 128 groups, four give 16 * 4 = 64, under 80.
            const DepthSplitPlan plan = plan_on(gpu_with(80), K_DEEP, true);

            EXPECT_EQ(plan.width, K_WIDTH);
            EXPECT_EQ(plan.column_lanes, std::size_t{2});
        }

        TEST(Small_GemmDepthSplitPlan, ColumnLanesStopAtSixteen)
        {
            // 16 lanes cover 64 columns: 16 * 1 = 16 groups, exactly the 16 units; 32 lanes pass the cap.
            EXPECT_EQ(plan_on(gpu_with(16), K_DEEP, true).column_lanes, std::size_t{16});
        }

        TEST(Small_GemmDepthSplitPlan, AGeometryIsGivenWhereTheTiledLaunchIsKept)
        {
            // A single compute unit is filled by the one tile, so the plan keeps the tiled launch.
            ASSERT_EQ(plan_on(gpu_with(1), K_DEEP, false).width, std::size_t{0});

            const DepthSplitPlan shape =
                Kernels::shape_depth_split<float>(gpu_with(1), K_EXTENT, K_EXTENT, 1, false);

            EXPECT_EQ(shape.width, K_WIDTH);
        }

        TEST_P(Small_GemmDepthSplitTimed, TakesTheKernelThatWasFasterOnTheRtx3080Ti)
        {
            const TimedProduct& p = GetParam();

            const DepthSplitPlan plan = Kernels::plan_depth_split<float>(
                gpu_with(80), p.m, p.n, p.k, 1, true,
                Kernels::gemm_tile_traits<float>()[static_cast<std::size_t>(p.tile)]);

            EXPECT_EQ(plan.width != 0, p.split_ms < p.tiled_ms);
        }

        INSTANTIATE_TEST_SUITE_P(
            Yolov4AndDeepProducts, Small_GemmDepthSplitTimed,
            ::testing::Values(
                TimedProduct{"M722N1024", 722, 1024, 4608, GemmTileRole::Large, 3.997, 0.669},
                TimedProduct{"M256N1152", 256, 1152, 11552, GemmTileRole::Dense, 1.923, 0.543},
                TimedProduct{"M128N1152", 128, 1152, 11552, GemmTileRole::Dense, 0.892, 0.470},
                TimedProduct{"M64N288", 64, 288, 184832, GemmTileRole::Dense, 4.35, 7.32},
                TimedProduct{"M64N64", 64, 64, 184832, GemmTileRole::Dense, 2.00, 8.11},
                TimedProduct{"M32N64", 32, 64, 184832, GemmTileRole::Dense, 2.35, 7.79},
                TimedProduct{"M27N32", 27, 32, 739328, GemmTileRole::Dense, 4.92, 34.95}),
            [](const ::testing::TestParamInfo<TimedProduct>& row)
            {
                return std::string(row.param.name);
            });
    } // namespace Test
} // namespace SushiBLAS
