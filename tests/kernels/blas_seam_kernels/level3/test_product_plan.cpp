/**************************************************************************/
/* test_product_plan.cpp                                                  */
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
 * @file test_product_plan.cpp
 * @brief Tests plan_product, the chooser of every level 3 product, on hand-built device profiles.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmStrategy;
            using Kernels::GemmTileRole;
            using Kernels::OperandTraits;
            using Kernels::ProductPlan;
            using Kernels::ProductProblem;
            using Kernels::StoreTraits;
            using Kind = Kernels::ProductPlan::Kind;

            /// @brief Rows of C of a weight-gradient product with too few tiles to fill a GPU.
            constexpr int64_t K_ROWS = 256;

            /// @brief Columns of C of that product.
            constexpr int64_t K_COLS = 1152;

            /// @brief The summed extent of that product.
            constexpr int64_t K_DEPTH = 11552;

            /// @brief A summed extent deep enough for every work-item of a split group.
            constexpr int64_t K_DEEP = 100000;

            /** @brief Returns a GPU profile with local memory for every catalog shape. */
            [[nodiscard]] Device::Profile gpu(std::size_t units)
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.compute_units = units;
                p.local_mem_bytes = 48 * 1024;
                p.local_mem_per_compute_unit = 100 * 1024;
                p.max_work_group_size = 256;
                p.sub_group_size = 32;
                return p;
            }

            /** @brief Returns a CPU profile whose blocking selects the packed product. */
            [[nodiscard]] Device::Profile packing_cpu()
            {
                Device::Profile p;
                p.is_cpu = true;
                p.compute_units = 4;
                p.blocking.min_operand_bytes = 0;
                p.blocking.min_register_blocks = 1;
                return p;
            }

            /** @brief Returns the plan of a FLOAT32 product of strided operands with a GEMM store. */
            [[nodiscard]] ProductPlan plan_float(const Device::Profile& profile,
                                                 const ProductProblem& problem, bool scratch,
                                                 const char* pin = "",
                                                 StoreTraits store = StoreTraits{})
            {
                return Kernels::plan_product<float>(profile, problem, OperandTraits{},
                                                    OperandTraits{}, store, scratch, pin,
                                                    GemmStrategy::automatic());
            }

            /** @brief Returns the work-groups the tiles of one role launch for an m x n C. */
            [[nodiscard]] int64_t tiles_of(GemmTileRole role, int64_t m, int64_t n)
            {
                const Kernels::GemmTileTraits shape =
                    Kernels::gemm_tile_traits<float>()[static_cast<std::size_t>(role)];
                return Kernels::gemm_output_tiles(
                    shape, Kernels::GemmTileProduct{m, n, K_DEEP, 1, Core::DataType::Float32});
            }
        } // namespace

        TEST(Small_ProductPlan, APackingCpuWithScratchTakesThePackedProduct)
        {
            const ProductPlan plan =
                plan_float(packing_cpu(), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, true);

            EXPECT_EQ(plan.kind, Kind::Packed);
            EXPECT_EQ(plan.scratch_bytes,
                      Kernels::plan_packed_product<float>(packing_cpu(), K_ROWS, K_COLS, K_DEPTH, 1)
                          .scratch_bytes);
        }

        TEST(Small_ProductPlan, AnIdleGpuWithScratchTakesTheDepthSlices)
        {
            const ProductPlan plan =
                plan_float(gpu(80), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, true);

            EXPECT_EQ(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.scratch_bytes, Kernels::plan_gemm_depth_slices<float>(
                                              gpu(80), K_ROWS, K_COLS, K_DEPTH, 1, "")
                                              .scratch_bytes);
        }

        TEST(Small_ProductPlan, AnOperandReadThroughAnotherBrickIsStillSliced)
        {
            // A symmetric operand is described with no contiguous row and no fragment load.
            const ProductPlan plan = Kernels::plan_product<float>(
                gpu(80), ProductProblem{K_COLS, K_ROWS, K_COLS, 1, {}}, OperandTraits{false, false},
                OperandTraits{}, StoreTraits{}, true, "", GemmStrategy::automatic());

            EXPECT_EQ(plan.kind, Kind::DepthSliced);
        }

        TEST(Small_ProductPlan, HALFOnTheMatrixUnitsTakesTheJointMatrixKernel)
        {
            Device::Profile profile = gpu(80);
            profile.supports_half_matrix = true;

            const ProductPlan plan = Kernels::plan_product<sycl::half>(
                profile, ProductProblem{64, 64, 64, 1, {}}, OperandTraits{true, true},
                OperandTraits{true, true}, StoreTraits{}, false, "", GemmStrategy::automatic());

            EXPECT_EQ(plan.kind, Kind::JointMatrix);
        }

        TEST(Small_ProductPlan, ASmallCWithADeepSumTakesTheDepthSplit)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{64, 64, K_DEEP, 1, {}}, false);

            EXPECT_EQ(plan.kind, Kind::DepthSplit);
            EXPECT_NE(plan.split.width, std::size_t{0});
        }

        TEST(Small_ProductPlan, ALargeProductTakesTheTiledKernelInTheChosenRole)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{2048, 2048, 2048, 1, {}}, false);

            ASSERT_TRUE(plan.tile.role.has_value());
            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, *plan.tile.role);
        }

        TEST(Small_ProductPlan, ACpuWithoutScratchTakesTheNoLocalKernel)
        {
            const ProductPlan plan =
                plan_float(packing_cpu(), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, false);

            EXPECT_EQ(plan.kind, Kind::NoLocal);
            EXPECT_FALSE(plan.falls_back);
        }

        TEST(Small_ProductPlan, ATiledStrategyIsTakenAsItNamesItsRole)
        {
            const ProductPlan plan = Kernels::plan_product<float>(
                gpu(80), ProductProblem{64, 64, K_DEEP, 1, {}}, OperandTraits{}, OperandTraits{},
                StoreTraits{}, true, "", GemmStrategy::local_tiled(GemmTileRole::Wide));

            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, GemmTileRole::Wide);
        }

        TEST(Small_ProductPlan, AStoreThatSkipsBlocksIsNeverSliced)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}},
                                                true, "", StoreTraits{false});

            EXPECT_NE(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{0});
        }

        TEST(Small_ProductPlan, AStoreThatSkipsBlocksIsNeverSplit)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{64, 64, K_DEEP, 1, {}}, false,
                                                "", StoreTraits{false});

            EXPECT_EQ(plan.kind, Kind::Tiled);
        }

        TEST(Small_ProductPlan, DepthSplitIsDecidedOnThePinnedTileNotOnBalanced)
        {
            const Device::Profile profile = gpu(32);
            ASSERT_GE(tiles_of(GemmTileRole::Balanced, 512, 512), 32);
            ASSERT_LT(tiles_of(GemmTileRole::Large, 512, 512), 32);

            const ProductPlan plan =
                plan_float(profile, ProductProblem{512, 512, K_DEEP, 1, {}}, false, "Large");

            EXPECT_EQ(plan.kind, Kind::DepthSplit);
        }

        TEST(Small_ProductPlan, APinnedTileThatFillsTheDeviceIsNotSplit)
        {
            const Device::Profile profile = gpu(32);
            ASSERT_LT(tiles_of(GemmTileRole::Balanced, 256, 256), 32);
            ASSERT_GE(tiles_of(GemmTileRole::Compact, 256, 256), 32);

            const ProductPlan plan =
                plan_float(profile, ProductProblem{256, 256, K_DEEP, 1, {}}, false, "Compact");

            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, GemmTileRole::Compact);
        }

        TEST(Small_ProductPlan, ASlicedPlanCarriesTheRefusalOfItsPin)
        {
            Device::Profile profile = gpu(80);
            profile.max_work_group_size = 64;

            const ProductPlan plan =
                plan_float(profile, ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, true, "Large");

            ASSERT_EQ(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.slices.pin, Kernels::GemmTilePinStatus::Refused);
        }

        namespace
        {
            /** @brief Returns the profile of an RTX 3080 Ti: 80 units, 48 KiB of local memory. */
            [[nodiscard]] Device::Profile sm_86()
            {
                Device::Profile p = gpu(80);
                p.architecture = Device::Architecture::NvidiaSm86;
                p.max_work_group_size = 1024;
                return p;
            }
        } // namespace

        /** @brief Holds one convolution product and the depth-sliced plan worked out by hand. */
        struct TileSliceRow
        {
            int64_t m;
            int64_t n;
            int64_t k;
            GemmTileRole role;
            int64_t slices;
            int64_t depth;
            int64_t groups; /**< Tiles of role times slices. */
        };

        class Small_ProductPlanTileSliceRow : public ::testing::TestWithParam<TileSliceRow>
        {
        };

        TEST_P(Small_ProductPlanTileSliceRow, AProductWithFewerTilesThanUnitsIsCutInDepthPerTile)
        {
            const TileSliceRow row = GetParam();

            const ProductPlan plan =
                plan_float(sm_86(), ProductProblem{row.m, row.n, row.k, 1, {}}, true);

            EXPECT_EQ(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.slices.role, row.role);
            EXPECT_EQ(plan.slices.slices, row.slices);
            EXPECT_EQ(plan.slices.depth, row.depth);
            EXPECT_EQ(tiles_of(row.role, row.m, row.n) * plan.slices.slices, row.groups);
            EXPECT_EQ(plan.scratch_bytes,
                      static_cast<std::size_t>(row.slices * row.m * row.n) * sizeof(float));
        }

        // Target occupancy is 4 groups/CU (320 on sm_86), bounded by scratch budget and K_MAX_DEPTH_SLICES.
        INSTANTIATE_TEST_SUITE_P(
            , Small_ProductPlanTileSliceRow,
            ::testing::Values(TileSliceRow{256, 1152, 11552, GemmTileRole::Large, 18, 656, 324},
                              TileSliceRow{64, 288, 184832, GemmTileRole::Dense, 64, 2896, 320},
                              TileSliceRow{256, 2304, 2888, GemmTileRole::Large, 9, 336, 324},
                              TileSliceRow{512, 2304, 2888, GemmTileRole::Large, 5, 592, 360},
                              TileSliceRow{32, 64, 184832, GemmTileRole::Compact, 159, 1168, 318}));

        TEST(Small_ProductPlan, ASquare4096ProductKeepsTheTiledLargePlan)
        {
            const ProductPlan plan =
                plan_float(sm_86(), ProductProblem{4096, 4096, 4096, 1, {}}, true);

            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, GemmTileRole::Large);
            EXPECT_EQ(plan.slices.slices, 0);
            EXPECT_EQ(plan.split.width, std::size_t{0});
            EXPECT_EQ(plan.scratch_bytes, std::size_t{0});
        }

        TEST(Small_ProductPlan, AProductTooShallowForTwoSlicesIsNotSliced)
        {
            // 384 K-steps hold one slice of K_MIN_SLICE_DEPTH, not two.
            const ProductPlan plan = plan_float(sm_86(), ProductProblem{256, 1152, 384, 1, {}}, true);

            EXPECT_NE(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{0});
        }

        TEST(Small_ProductPlan, AFloat64ProductWithFewerTilesThanUnitsIsSlicedByTheSameRule)
        {
            const ProductPlan plan = Kernels::plan_product<double>(
                sm_86(), ProductProblem{256, 1152, 11552, 1, {}}, OperandTraits{}, OperandTraits{},
                StoreTraits{}, true, "", GemmStrategy::automatic());

            EXPECT_EQ(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.slices.role, GemmTileRole::Large);
            EXPECT_EQ(plan.slices.slices, 5);
        }

        /** @brief Names a store that declares it writes every block. */
        struct FullStore
        {
            /** @brief Every block of C is written. */
            static constexpr bool K_WRITES_EVERY_BLOCK = true;
        };

        /** @brief Names a store that declares nothing, as a triangle store. */
        struct SkippingStore
        {

        };

        TEST(Small_ProductPlan, AStoreThatDeclaresNothingCompilesNoSlicedSplitOrMatrixKernel)
        {
            using Allowed = Kernels::ProductKernels<sycl::half, Kernels::OperandAccess,
                                                    Kernels::OperandAccess, SkippingStore>;

            EXPECT_FALSE(Allowed::K_DEPTH_SLICED);
            EXPECT_FALSE(Allowed::K_DEPTH_SPLIT);
            EXPECT_FALSE(Allowed::K_JOINT_MATRIX);
            EXPECT_FALSE(Allowed::store_traits().writes_every_block);
        }

        TEST(Small_ProductPlan, AFloatProductCompilesNoMatrixKernel)
        {
            using Allowed = Kernels::ProductKernels<float, Kernels::OperandAccess,
                                                    Kernels::OperandAccess, FullStore>;

            EXPECT_TRUE(Allowed::K_DEPTH_SLICED);
            EXPECT_TRUE(Allowed::K_DEPTH_SPLIT);
            EXPECT_FALSE(Allowed::K_JOINT_MATRIX);
        }

        TEST(Small_ProductPlan, AHALFProductOverStridedOperandsCompilesTheMatrixKernel)
        {
            using Allowed = Kernels::ProductKernels<sycl::half, Kernels::OperandAccess,
                                                    Kernels::OperandAccess, FullStore>;

            EXPECT_TRUE(Allowed::K_JOINT_MATRIX);
        }

        TEST(Small_ProductPlan, ScratchTooSmallForThePackedPlanIsNotReady)
        {
            const ProductPlan plan =
                plan_float(packing_cpu(), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, true);
            alignas(64) static unsigned char byte = 0;

            EXPECT_FALSE(Kernels::ready_scratch_plan<float>(plan, &byte, 1).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
