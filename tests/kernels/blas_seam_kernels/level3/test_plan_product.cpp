/**************************************************************************/
/* test_plan_product.cpp                                                  */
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
 * @file test_plan_product.cpp
 * @brief Tests plan_product, the chooser of every level 3 product, on hand-built device profiles.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

#include "support/product_step_subject.hpp"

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

            /** @brief Returns the plan of a row-major HALF product of order @p order. */
            [[nodiscard]] ProductPlan plan_half(const Device::Profile& profile, int64_t order,
                                                bool scratch)
            {
                const OperandTraits rows{true, true, false, order};
                return Kernels::plan_product<sycl::half>(
                    profile, ProductProblem{order, order, order, 1, {}}, rows, rows, StoreTraits{},
                    scratch, "", GemmStrategy::automatic());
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

        TEST(Small_PlanProduct, APackingCpuWithScratchTakesThePackedProduct)
        {
            const ProductPlan plan =
                plan_float(packing_cpu(), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, true);

            EXPECT_EQ(plan.kind, Kind::Packed);
            EXPECT_EQ(plan.scratch_bytes,
                      Kernels::plan_packed_product<float>(packing_cpu(), K_ROWS, K_COLS, K_DEPTH, 1)
                          .scratch_bytes);
        }

        TEST(Small_PlanProduct, AnIdleGpuWithScratchTakesTheDepthSlices)
        {
            const ProductPlan plan =
                plan_float(gpu(80), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, true);

            EXPECT_EQ(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.scratch_bytes, Kernels::plan_gemm_depth_slices<float>(
                                              gpu(80), K_ROWS, K_COLS, K_DEPTH, 1, "")
                                              .scratch_bytes);
        }

        TEST(Small_PlanProduct, AnOperandReadThroughAnotherBrickIsStillSliced)
        {
            // A symmetric operand is described with no contiguous row and no fragment load.
            const ProductPlan plan = Kernels::plan_product<float>(
                gpu(80), ProductProblem{K_COLS, K_ROWS, K_COLS, 1, {}}, OperandTraits{false, false},
                OperandTraits{}, StoreTraits{}, true, "", GemmStrategy::automatic());

            EXPECT_EQ(plan.kind, Kind::DepthSliced);
        }

        TEST(Small_PlanProduct, HALFOnTheMatrixUnitsTakesTheJointMatrixKernel)
        {
            const ProductPlan plan =
                plan_half(matrix_gpu(Device::MatrixUnit::NvidiaMmaSm80, 860), 64, false);

            EXPECT_EQ(plan.kind, Kind::JointMatrix);
        }

        TEST(Small_PlanProduct, AUnitWithoutAVerifiedPolicyTakesTheTiledKernel)
        {
            const ProductPlan plan =
                plan_half(matrix_gpu(Device::MatrixUnit::AmdWmmaGfx11, 0), 2048, false);

            EXPECT_EQ(plan.kind, Kind::Tiled);
        }

        TEST(Small_PlanProduct, ATensorCoreWhoseImageHoldsNoPolicyTakesTheTiledKernel)
        {
            const ProductPlan plan =
                plan_half(matrix_gpu(Device::MatrixUnit::NvidiaMmaSm80, 0), 2048, false);

            EXPECT_EQ(plan.kind, Kind::Tiled);
        }

        TEST(Small_PlanProduct, AHALFProductWhoseTensorCoreTilesFillTheDeviceIsNotSliced)
        {
            // 8 x 16 Tensor Core tiles against 80 units.
            const ProductPlan plan =
                plan_half(matrix_gpu(Device::MatrixUnit::NvidiaMmaSm80, 860), 1024, true);

            EXPECT_EQ(plan.kind, Kind::JointMatrix);
        }

        TEST(Small_PlanProduct, ASmallCWithADeepSumTakesTheDepthSplit)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{64, 64, K_DEEP, 1, {}}, false);

            EXPECT_EQ(plan.kind, Kind::DepthSplit);
            EXPECT_NE(plan.split.width, std::size_t{0});
        }

        TEST(Small_PlanProduct, ALargeProductTakesTheTiledKernelInTheChosenRole)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{2048, 2048, 2048, 1, {}}, false);

            ASSERT_TRUE(plan.tile.role.has_value());
            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, *plan.tile.role);
        }

        TEST(Small_PlanProduct, ACpuWithoutScratchTakesTheNoLocalKernel)
        {
            const ProductPlan plan =
                plan_float(packing_cpu(), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}}, false);

            EXPECT_EQ(plan.kind, Kind::NoLocal);
            EXPECT_FALSE(plan.falls_back);
        }

        TEST(Small_PlanProduct, ATiledStrategyIsTakenAsItNamesItsRole)
        {
            const ProductPlan plan = Kernels::plan_product<float>(
                gpu(80), ProductProblem{64, 64, K_DEEP, 1, {}}, OperandTraits{}, OperandTraits{},
                StoreTraits{}, true, "", GemmStrategy::local_tiled(GemmTileRole::Wide));

            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, GemmTileRole::Wide);
        }

        TEST(Small_PlanProduct, AStoreThatSkipsBlocksIsNeverSliced)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{K_ROWS, K_COLS, K_DEPTH, 1, {}},
                                                true, "", StoreTraits{false});

            EXPECT_NE(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{0});
        }

        TEST(Small_PlanProduct, AStoreThatSkipsBlocksIsNeverSplit)
        {
            const ProductPlan plan = plan_float(gpu(80), ProductProblem{64, 64, K_DEEP, 1, {}}, false,
                                                "", StoreTraits{false});

            EXPECT_EQ(plan.kind, Kind::Tiled);
        }

        TEST(Small_PlanProduct, DepthSplitIsDecidedOnThePinnedTileNotOnBalanced)
        {
            // A unit computes 1152 cells of C split, 4096 in a Balanced tile and 16384 in a Large.
            const ProductProblem problem{192, 192, K_DEEP, 1, {}};

            EXPECT_EQ(plan_float(gpu(32), problem, false, "Large").kind, Kind::DepthSplit);
            EXPECT_EQ(plan_float(gpu(32), problem, false, "Balanced").kind, Kind::Tiled);
        }

        TEST(Small_PlanProduct, APinnedTileThatFillsTheDeviceIsNotSplit)
        {
            const Device::Profile profile = gpu(32);
            ASSERT_LT(tiles_of(GemmTileRole::Balanced, 256, 256), 32);
            ASSERT_GE(tiles_of(GemmTileRole::Compact, 256, 256), 32);

            const ProductPlan plan =
                plan_float(profile, ProductProblem{256, 256, K_DEEP, 1, {}}, false, "Compact");

            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, GemmTileRole::Compact);
        }

        TEST(Small_PlanProduct, ASlicedPlanCarriesTheRefusalOfItsPin)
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
            /** @brief Returns the plan, with scratch, of a FLOAT32 product of vector operands. */
            [[nodiscard]] ProductPlan plan_fetched(const ProductProblem& problem)
            {
                const OperandTraits fetched{true, false, true};
                return Kernels::plan_product<float>(folding_sm_86(), problem, fetched, fetched,
                                                    StoreTraits{}, true, "",
                                                    GemmStrategy::automatic());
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

        class Small_PlanProductTileSliceRow : public ::testing::TestWithParam<TileSliceRow>
        {
        };

        TEST_P(Small_PlanProductTileSliceRow, AProductWithFewerTilesThanUnitsIsCutInDepthPerTile)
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
            , Small_PlanProductTileSliceRow,
            ::testing::Values(TileSliceRow{256, 1152, 11552, GemmTileRole::Large, 18, 656, 324},
                              TileSliceRow{64, 288, 184832, GemmTileRole::Dense, 64, 2896, 320},
                              TileSliceRow{256, 2304, 2888, GemmTileRole::Large, 9, 336, 324},
                              TileSliceRow{512, 2304, 2888, GemmTileRole::Large, 5, 592, 360},
                              TileSliceRow{32, 64, 184832, GemmTileRole::Compact, 159, 1168, 318}));

        TEST(Small_PlanProduct, ASquare4096ProductKeepsTheTiledLargePlan)
        {
            const ProductPlan plan =
                plan_float(sm_86(), ProductProblem{4096, 4096, 4096, 1, {}}, true);

            EXPECT_EQ(plan.kind, Kind::Tiled);
            EXPECT_EQ(plan.role, GemmTileRole::Large);
            EXPECT_EQ(plan.slices.slices, 0);
            EXPECT_EQ(plan.split.width, std::size_t{0});
            EXPECT_EQ(plan.scratch_bytes, std::size_t{0});
        }

        /** @brief Holds a product stream-K outran every other kernel on, on an RTX 3080 Ti. */
        class Small_PlanProductShared : public ::testing::TestWithParam<ProductProblem>
        {

        };

        TEST_P(Small_PlanProductShared, AFoldingGpuSharesTheKTiles)
        {
            EXPECT_EQ(plan_fetched(GetParam()).kind, Kind::StreamK);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_PlanProductShared,
            ::testing::Values(ProductProblem{1024, 1024, 1024, 1, {}},
                              ProductProblem{2048, 2048, 2048, 1, {}},
                              ProductProblem{256, 2304, 2888, 1, {}},
                              ProductProblem{722, 1024, 4608, 1, {}},
                              ProductProblem{2888, 512, 2304, 1, {}},
                              ProductProblem{2888, 256, 2304, 1, {}}),
            [](const ::testing::TestParamInfo<ProductProblem>& info)
            {
                return "M" + std::to_string(static_cast<std::size_t>(info.param.m)) + "N" +
                       std::to_string(static_cast<std::size_t>(info.param.n)) + "K" +
                       std::to_string(static_cast<std::size_t>(info.param.k));
            });

        TEST(Small_PlanProduct, AFoldingGpuSharesASquareOfOrder1024AmongOneWorkerAUnit)
        {
            const ProductPlan plan = plan_fetched(ProductProblem{1024, 1024, 1024, 1, {}});

            EXPECT_EQ(plan.stream_k.workers, 80);
        }

        TEST(Small_PlanProduct, AStreamKSquareOfOrder1024LeasesTheLargerScratchOfItsFourSlices)
        {
            // Four 256-deep slices of 1024 x 1024 floats outweigh 80 Large tiles and 324 bytes.
            constexpr std::size_t K_FOUR_SLICES_BYTES = 4u * 1024u * 1024u * 4u;

            const ProductPlan plan = plan_fetched(ProductProblem{1024, 1024, 1024, 1, {}});

            EXPECT_EQ(plan.scratch_bytes, K_FOUR_SLICES_BYTES);
        }

        TEST(Small_PlanProduct, AFoldingGpuRunsTheSeventyTwoTileWeightGradientWithoutSharing)
        {
            const ProductPlan plan = plan_fetched(ProductProblem{512, 2304, 2888, 1, {}});

            EXPECT_NE(plan.kind, Kind::StreamK);
        }

        TEST(Small_PlanProduct, AFoldingGpuKeepsTheTiledLargePlanForASquareOfOrder4096)
        {
            const ProductPlan plan = plan_fetched(ProductProblem{4096, 4096, 4096, 1, {}});

            EXPECT_EQ(plan.kind, Kind::Tiled);
        }

        TEST(Small_PlanProduct, AStreamKPlanLeasesTheDepthSlicesItsLaunchMayDecline)
        {
            const ProductPlan plan = plan_fetched(ProductProblem{256, 2304, 2888, 1, {}});

            EXPECT_EQ(plan.kind, Kind::StreamK);
            EXPECT_EQ(plan.slices.slices, 9);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{9 * 256 * 2304} * sizeof(float));
        }

        TEST(Small_PlanProduct, OperandsThatLoadByElementAreNeverShared)
        {
            const ProductPlan plan = Kernels::plan_product<float>(
                folding_sm_86(), ProductProblem{1024, 1024, 1024, 1, {}}, OperandTraits{},
                OperandTraits{}, StoreTraits{}, true, "", GemmStrategy::automatic());

            EXPECT_NE(plan.kind, Kind::StreamK);
        }

        TEST(Small_PlanProduct, AProductTooShallowForTwoSlicesIsNotSliced)
        {
            // 384 K-steps hold one slice of K_MIN_SLICE_DEPTH, not two.
            const ProductPlan plan = plan_float(sm_86(), ProductProblem{256, 1152, 384, 1, {}}, true);

            EXPECT_NE(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{0});
        }

        TEST(Small_PlanProduct, AFloat64ProductWithFewerTilesThanUnitsIsSlicedByTheSameRule)
        {
            const ProductPlan plan = Kernels::plan_product<double>(
                sm_86(), ProductProblem{256, 1152, 11552, 1, {}}, OperandTraits{}, OperandTraits{},
                StoreTraits{}, true, "", GemmStrategy::automatic());

            EXPECT_EQ(plan.kind, Kind::DepthSliced);
            EXPECT_EQ(plan.slices.role, GemmTileRole::Large);
            EXPECT_EQ(plan.slices.slices, 5);
        }
    } // namespace Test
} // namespace SushiBLAS
