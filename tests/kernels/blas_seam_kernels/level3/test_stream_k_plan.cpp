/**************************************************************************/
/* test_stream_k_plan.cpp                                                 */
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
 * @file test_stream_k_plan.cpp
 * @brief Tests when a product runs as one stream-K launch and the scratch that launch takes.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        using Kernels::GemmTileRole;
        using Kernels::StreamKPlan;

        namespace
        {
            /** @brief Returns a GPU of @p units units, local memory and device-scope atomics. */
            [[nodiscard]] Device::Profile folding_gpu(std::size_t units)
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.supports_device_scope_fold = true;
                p.compute_units = units;
                p.local_mem_bytes = 48 * 1024;
                p.max_work_group_size = 1024;
                p.sub_group_size = 32;
                return p;
            }

            /** @brief Returns a 128 x 128 block of 16-deep K tiles, the Large FLOAT32 tile. */
            [[nodiscard]] Kernels::GemmTileTraits large_block()
            {
                Kernels::GemmTileTraits shape;
                shape.role = GemmTileRole::Large;
                shape.block_m = 128;
                shape.block_n = 128;
                shape.tile_k = 16;
                shape.work_group_items = 256;
                return shape;
            }
        } // namespace

        TEST(Small_StreamKPays, EighteenTilesOnOneHundredSixtyWorkersShareTheirKTiles)
        {
            EXPECT_TRUE(Kernels::stream_k_pays(18, 722, 160));
        }

        TEST(Small_StreamKPays, AFullLastWaveRunsWhole)
        {
            EXPECT_FALSE(Kernels::stream_k_pays(320, 100, 160));
        }

        TEST(Small_StreamKPays, TheOrder4096SquareOf1024TilesOnEightyWorkersRunsWhole)
        {
            EXPECT_FALSE(Kernels::stream_k_pays(1024, 256, 80));
        }

        TEST(Small_StreamKPays, TenIdleSlotsOf320AreUnderASixthAndRunWhole)
        {
            EXPECT_FALSE(Kernels::stream_k_pays(310, 100, 160));
        }

        TEST(Small_StreamKPays, SixtyFourTilesOnEightyWorkersShareTheirKTiles)
        {
            EXPECT_TRUE(Kernels::stream_k_pays(64, 64, 80));
        }

        TEST(Small_StreamKPays, SeventyTwoTilesOnEightyWorkersRunWhole)
        {
            EXPECT_FALSE(Kernels::stream_k_pays(72, 181, 80));
        }

        TEST(Small_StreamKPays, FewerThanEightKTilesAWorkerRunWhole)
        {
            EXPECT_FALSE(Kernels::stream_k_pays(18, 8, 160));
        }

        TEST(Small_StreamKPlan, AWeightGradientOnEightyUnitsTakesOneWorkerAUnit)
        {
            const StreamKPlan plan = Kernels::plan_stream_k(folding_gpu(80), 256, 1152, 11552, 1,
                                                            large_block(), sizeof(float));

            EXPECT_EQ(plan.workers, 80);
            EXPECT_EQ(plan.role, GemmTileRole::Large);
            EXPECT_EQ(plan.tile_bytes, std::size_t{128 * 128 * 4});
        }

        TEST(Small_StreamKPlan, TheScratchHoldsAPartialTileAWorkerThenTheTicketCells)
        {
            const StreamKPlan plan = Kernels::plan_stream_k(folding_gpu(80), 256, 1152, 11552, 1,
                                                            large_block(), sizeof(float));

            EXPECT_EQ(plan.cells_offset(), std::size_t{80 * 65536});
            EXPECT_EQ(plan.scratch_bytes, std::size_t{80 * 65536 + 81 * 4});
        }

        TEST(Small_StreamKPlan, ADeviceWithoutDeviceScopeAtomicsRunsNone)
        {
            Device::Profile profile = folding_gpu(80);
            profile.supports_device_scope_fold = false;

            EXPECT_FALSE(Kernels::plan_stream_k(profile, 256, 1152, 11552, 1, large_block(),
                                                sizeof(float))
                             .runs());
        }

        TEST(Small_StreamKPlan, ADeviceWithoutDedicatedLocalMemoryRunsNone)
        {
            Device::Profile profile = folding_gpu(80);
            profile.has_dedicated_local_memory = false;

            EXPECT_FALSE(Kernels::plan_stream_k(profile, 256, 1152, 11552, 1, large_block(),
                                                sizeof(float))
                             .runs());
        }

        TEST(Small_StreamKPlan, AProductThatFillsItsWavesRunsNone)
        {
            EXPECT_FALSE(Kernels::plan_stream_k(folding_gpu(80), 2048, 1280, 4096, 1,
                                                large_block(), sizeof(float))
                             .runs());
        }

        TEST(Small_StreamKReady, AnAlignedScratchOfThePlansBytesIsReady)
        {
            const StreamKPlan plan{4, GemmTileRole::Large, 64, 4 * 64 + 5 * 4};
            alignas(16) unsigned char scratch[4 * 64 + 5 * 4] = {};

            EXPECT_TRUE(Kernels::stream_k_is_ready(plan, scratch, sizeof(scratch)));
        }

        TEST(Small_StreamKReady, AScratchOneByteShortIsNotReady)
        {
            const StreamKPlan plan{4, GemmTileRole::Large, 64, 4 * 64 + 5 * 4};
            alignas(16) unsigned char scratch[4 * 64 + 5 * 4] = {};

            EXPECT_FALSE(Kernels::stream_k_is_ready(plan, scratch, plan.scratch_bytes - 1));
        }

        TEST(Small_StreamKReady, AScratchOffTheSixteenByteGridIsNotReady)
        {
            const StreamKPlan plan{4, GemmTileRole::Large, 64, 4 * 64 + 5 * 4};
            alignas(16) unsigned char scratch[4 * 64 + 5 * 4 + 16] = {};

            EXPECT_FALSE(Kernels::stream_k_is_ready(plan, scratch + 4, plan.scratch_bytes));
        }

        TEST(Small_StreamKReady, NoScratchIsNotReady)
        {
            const StreamKPlan plan{4, GemmTileRole::Large, 64, 4 * 64 + 5 * 4};

            EXPECT_FALSE(Kernels::stream_k_is_ready(plan, nullptr, plan.scratch_bytes));
        }

        TEST(Small_StreamKTile, TheFastKernelRunsThePrefetchedFloatTilesOnly)
        {
            EXPECT_TRUE(Kernels::stages_fast_float_tile<float>(GemmTileRole::Large));
            EXPECT_TRUE(Kernels::stages_fast_float_tile<float>(GemmTileRole::Dense));
            EXPECT_TRUE(Kernels::stages_fast_float_tile<float>(GemmTileRole::DenseTall));
            EXPECT_TRUE(Kernels::stages_fast_float_tile<float>(GemmTileRole::DenseWide));
            EXPECT_FALSE(Kernels::stages_fast_float_tile<float>(GemmTileRole::Balanced));
            EXPECT_FALSE(Kernels::stages_fast_float_tile<double>(GemmTileRole::Large));
        }
    } // namespace Test
} // namespace SushiBLAS
