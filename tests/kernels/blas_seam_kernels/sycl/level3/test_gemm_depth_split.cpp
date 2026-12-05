/**************************************************************************/
/* test_gemm_depth_split.cpp                                              */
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
 * @file test_gemm_depth_split.cpp
 * @brief Tests when the depth-split plan keeps the tiled launch, with no device.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Rows and columns of the products: one Balanced tile of C.
            constexpr int64_t K_EXTENT = 64;

            /// @brief The summed extent: deep enough for every work-item of a group to take 16 steps.
            constexpr int64_t K_DEEP = 100000;

            /** @brief Returns a GPU profile with local memory and the given compute units. */
            [[nodiscard]] Device::Profile gpu_with(std::size_t units)
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.compute_units = units;
                p.local_mem_bytes = 48 * 1024;
                p.local_mem_per_compute_unit = 100 * 1024;
                p.max_work_group_size = 64;
                p.sub_group_size = 32;
                return p;
            }

            /** @brief Returns the plan of a deep product of one tile of C on a profile. */
            [[nodiscard]] Kernels::SYCL::Detail::DepthSplitPlan plan_on(const Device::Profile& p)
            {
                return Kernels::SYCL::Detail::plan_depth_split<float>(
                    p, K_EXTENT, K_EXTENT, K_DEEP, 1, false,
                    Kernels::gemm_tile_traits_of<float, Kernels::GemmTileRole::Balanced>());
            }
        } // namespace

        TEST(Small_GemmDepthSplit, ADeviceWithoutLocalMemoryKeepsTheTiledLaunch)
        {
            Device::Profile profile = gpu_with(80);
            profile.has_dedicated_local_memory = false;

            EXPECT_EQ(plan_on(profile).width, std::size_t{0});
        }

        TEST(Small_GemmDepthSplit, ATiledLaunchThatFillsTheUnitsKeepsTheTiledLaunch)
        {
            // One tile of C is one work-group, which fills the one compute unit there is.
            EXPECT_EQ(plan_on(gpu_with(1)).width, std::size_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS
