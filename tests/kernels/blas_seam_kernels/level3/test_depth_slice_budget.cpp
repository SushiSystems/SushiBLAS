/**************************************************************************/
/* test_depth_slice_budget.cpp                                            */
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
 * @file test_depth_slice_budget.cpp
 * @brief Tests scratch-budgeted depth slicing and HALF float-partial planning without a device.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a synthetic RTX 3080 Ti profile (80 SMs, 100 KiB local/CU). */
            Device::Profile make_rtx_3080_ti() noexcept
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.compute_units = 80;
                p.max_work_group_size = 1024;
                p.sub_group_size = 32;
                p.local_mem_bytes = 48 * 1024;
                p.local_mem_per_compute_unit = 100 * 1024;
                p.architecture = Device::Architecture::NvidiaSm86;
                return p;
            }
        } // namespace

        /** @brief Tests that yolov4 dW 27x32x739328 chooses 320 slices to fill all 80 SMs. */
        TEST(Small_DepthSliceBudget, Yolov4DwFillsAllComputeUnits)
        {
            const Device::Profile gpu = make_rtx_3080_ti();
            const int64_t slices = Kernels::choose_depth_slices(
                1, 739328, 27, 32, 1, gpu, Kernels::K_DEFAULT_DEPTH_SLICE_SCRATCH_BYTES,
                sizeof(float));

            EXPECT_EQ(slices, int64_t{320});
        }

        /** @brief Tests that a tight scratch budget caps the chosen slice count. */
        TEST(Small_DepthSliceBudget, ScratchBudgetCapsSliceCount)
        {
            const Device::Profile gpu = make_rtx_3080_ti();
            // 16 x 16 float = 1024 bytes per slice; 4096-byte budget allows at most 4 slices.
            const int64_t slices =
                Kernels::choose_depth_slices(1, 100000, 16, 16, 1, gpu, 4096, sizeof(float));

            EXPECT_EQ(slices, int64_t{4});
        }

        /** @brief Tests that HALF depth slicing is enabled and sizes scratch in float partials. */
        TEST(Small_DepthSliceBudget, HalfDepthSlicingSizesScratchInFloatPartials)
        {
            const Device::Profile gpu = make_rtx_3080_ti();
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<sycl::half>(gpu, 32, 64, 184832, 1, "");

            EXPECT_GT(plan.slices, int64_t{8});
            EXPECT_EQ(plan.scratch_bytes,
                      static_cast<std::size_t>(plan.slices * 32 * 64) * sizeof(float));
        }
    } // namespace Test
} // namespace SushiBLAS
