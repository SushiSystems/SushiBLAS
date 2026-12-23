/**************************************************************************/
/* test_tiled_launch.cpp                                                  */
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
 * @file test_tiled_launch.cpp
 * @brief Tests the range of a tiled launch and which devices it is pinned and hosted on.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_launch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Tiled = Kernels::SYCL::Detail;

            /// @brief The FLOAT32 Large shape: blocks of 128 x 128, 256 work-items.
            using Large = Kernels::GemmTile<float, Kernels::GemmTileRole::Large>;

            /** @brief Returns a GPU whose compiler picks 16 lanes for the tiled kernels. */
            [[nodiscard]] Device::Profile sixteen_lane_gpu(Device::Vendor vendor)
            {
                Device::Profile profile;
                profile.vendor = vendor;
                profile.is_cpu = false;
                profile.tiled_sub_group_size = 16;
                return profile;
            }

            /** @brief Returns a profile with this much local memory and this work-group size. */
            [[nodiscard]] Device::Profile profile_with(std::size_t local_bytes, std::size_t items)
            {
                Device::Profile profile;
                profile.local_mem_bytes = local_bytes;
                profile.max_work_group_size = items;
                return profile;
            }
        } // namespace

        TEST(Small_TiledLaunch, EachBlockOfEachSliceOfEachEntryGetsOneWorkGroup)
        {
            // 130 rows need two blocks, 65 columns one; 2 entries of 3 slices.
            const sycl::nd_range<3> range =
                Tiled::tiled_launch_range<Large>(130, 65, 2, Tiled::DepthSlices{3, 64, 0});

            EXPECT_EQ(range.get_global_range(), (sycl::range<3>(6, 32, 16)));
            EXPECT_EQ(range.get_local_range(), (sycl::range<3>(1, 16, 16)));
        }

        TEST(Small_TiledLaunch, ADeviceHostsTheTileWhenBothStagesFitItsLocalMemory)
        {
            const std::size_t both = 2 * Large::local_mem_bytes();

            EXPECT_TRUE(Tiled::hosts_double_tile<Large>(profile_with(both, 256)));
            EXPECT_FALSE(Tiled::hosts_double_tile<Large>(profile_with(both - 1, 256)));
            EXPECT_FALSE(Tiled::hosts_double_tile<Large>(profile_with(both, 255)));
        }

        TEST(Small_TiledLaunch, OnlyAnIntelGpuRunsThePinnedTileOnceItIsVerified)
        {
            EXPECT_EQ(Tiled::pins_tile_lanes(sixteen_lane_gpu(Device::Vendor::Intel)),
                      Tiled::K_SIMD16_TILE_VERIFIED);
            EXPECT_FALSE(Tiled::pins_tile_lanes(sixteen_lane_gpu(Device::Vendor::Amd)));
        }

        TEST(Small_TiledLaunch, AnIntelCpuIsNotPinned)
        {
            Device::Profile cpu = sixteen_lane_gpu(Device::Vendor::Intel);
            cpu.is_cpu = true;

            EXPECT_FALSE(Tiled::pins_tile_lanes(cpu));
        }
    } // namespace Test
} // namespace SushiBLAS
