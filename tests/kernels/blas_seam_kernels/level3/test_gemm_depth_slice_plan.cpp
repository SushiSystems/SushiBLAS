/**************************************************************************/
/* test_gemm_depth_slice_plan.cpp                                         */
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
 * @file test_gemm_depth_slice_plan.cpp
 * @brief Tests the plan that cuts the K extent of an under-filled tiled GEMM into slices.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the Tensor Core policy of an RTX 3080 Ti on its 128 x 64 block. */
            [[nodiscard]] Kernels::MatrixPolicyChoice large_block()
            {
                // Three stages of 128 + 64 lines of 32 halves.
                return Kernels::MatrixPolicyChoice{Kernels::MatrixPolicyId{}, false,
                                                   3 * (128 + 64) * 32 * 2};
            }

            /** @brief Returns the same policy on its 64 x 64 block. */
            [[nodiscard]] Kernels::MatrixPolicyChoice small_block()
            {
                // Three stages of 64 + 64 lines of 32 halves.
                return Kernels::MatrixPolicyChoice{Kernels::MatrixPolicyId{}, true,
                                                   3 * (64 + 64) * 32 * 2};
            }

            /** @brief Returns the profile of an RTX 3080 Ti: 80 units, 48 KiB of local memory. */
            [[nodiscard]] Device::Profile sm_86()
            {
                Device::Profile p;
                p.is_cpu = false;
                p.has_dedicated_local_memory = true;
                p.architecture = Device::Architecture::NvidiaSm86;
                p.compute_units = 80;
                p.local_mem_bytes = 48 * 1024;
                p.local_mem_per_compute_unit = 100 * 1024;
                p.max_work_group_size = 1024;
                p.sub_group_size = 32;
                return p;
            }

            /** @brief Returns the profile of a CPU device, which has no dedicated local memory. */
            [[nodiscard]] Device::Profile cpu()
            {
                Device::Profile p;
                p.is_cpu = true;
                p.local_mem_bytes = 256 * 1024;
                p.max_work_group_size = 8192;
                p.compute_units = 12;
                return p;
            }

            /** @brief Returns a FLOAT32 problem on 64 x 64 tiles of depth 16, 80 units of 8 groups. */
            [[nodiscard]] Kernels::GemmDepthSliceProblem float_problem(int64_t m, int64_t n,
                                                                       int64_t k, int64_t batch)
            {
                return Kernels::GemmDepthSliceProblem{m, n, k, batch, 64, 64, 16, 80, 8, 4};
            }
        } // namespace

        /** @brief Holds one problem and the plan the slicing rule gives it by hand. */
        struct SliceRow
        {
            int64_t m;
            int64_t n;
            int64_t k;
            int64_t batch;
            int64_t slices;
            int64_t depth;
            std::size_t scratch_bytes;
        };

        class Small_GemmDepthSlicePlanRow : public ::testing::TestWithParam<SliceRow>
        {
        };

        TEST_P(Small_GemmDepthSlicePlanRow, SlicesFillFourGroupsPerUnitWithWholeKTiles)
        {
            const SliceRow row = GetParam();

            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_depth_slices(float_problem(row.m, row.n, row.k, row.batch));

            EXPECT_EQ(plan.slices, row.slices);
            EXPECT_EQ(plan.depth, row.depth);
            EXPECT_EQ(plan.scratch_bytes, row.scratch_bytes);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_GemmDepthSlicePlanRow,
            ::testing::Values(SliceRow{256, 1152, 11552, 1, 5, 2320, 5 * 256 * 1152 * 4},
                              SliceRow{64, 64, 184832, 1, 313, 592, 313 * 64 * 64 * 4},
                              SliceRow{64, 64, 512, 1, 2, 256, 2 * 64 * 64 * 4},
                              SliceRow{64, 64, 512, 3, 2, 256, 2 * 3 * 64 * 64 * 4},
                              SliceRow{1024, 4608, 722, 1, 0, 0, 0},
                              SliceRow{64, 64, 184832, 320, 0, 0, 0},
                              SliceRow{640, 512, 4096, 1, 0, 0, 0},
                              SliceRow{64, 64, 300, 1, 0, 0, 0}));

        TEST(Small_GemmDepthSlicePlan, AUnitThatHoldsOneGroupAimsForOneGroupPerUnit)
        {
            // 20 tiles against 80 groups: 4 slices; 8 groups a unit would ask for 16.
            Kernels::GemmDepthSliceProblem problem = float_problem(256, 320, 184832, 1);
            problem.groups_per_unit = 1;

            EXPECT_EQ(Kernels::plan_depth_slices(problem).slices, 4);
        }

        TEST(Small_GemmDepthSlicePlan, ATileIsNeverCutIntoMoreThanMaxDepthSlices)
        {
            Kernels::GemmDepthSliceProblem problem = float_problem(64, 64, 184832, 1);
            problem.compute_units = 200;
            const Kernels::GemmDepthSlicePlan plan = Kernels::plan_depth_slices(problem);

            EXPECT_LE(plan.slices, Kernels::K_MAX_DEPTH_SLICES);
            EXPECT_GT(plan.slices, 320);
        }

        TEST(Small_GemmDepthSlicePlan, AProductWithAsManyTilesAsUnitsIsNotSliced)
        {
            // 80 Balanced tiles on 80 units, though 320 groups would fill them.
            EXPECT_EQ(Kernels::plan_depth_slices(float_problem(640, 512, 4096, 1)).slices, 0);
        }

        TEST(Small_GemmDepthSlicePlan, AWavefrontOf64AndMoreUnitsChangeOnlyTheGroupCount)
        {
            Device::Profile gfx90a = sm_86();
            gfx90a.architecture = Device::Architecture::AmdGfx90a;
            gfx90a.compute_units = 110;
            gfx90a.sub_group_size = 64;
            gfx90a.local_mem_bytes = 64 * 1024;
            gfx90a.local_mem_per_compute_unit = 64 * 1024;

            // 100 Balanced tiles: under 110 units, though over the 80 of sm_86.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<float>(gfx90a, 640, 640, 184832, 1, "Balanced");

            EXPECT_EQ(plan.slices, 5);
            EXPECT_EQ(Kernels::plan_gemm_depth_slices<float>(sm_86(), 640, 640, 184832, 1,
                                                             "Balanced")
                          .slices,
                      0);
        }

        TEST(Small_GemmDepthSlicePlan, Float32PinnedToBalancedIsCutForTheBalancedTile)
        {
            // 72 Balanced tiles against 320 target groups: 5 slices of 145 K tiles of 16 each.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<float>(sm_86(), 256, 1152, 11552, 1, "Balanced");

            EXPECT_EQ(plan.role, Kernels::GemmTileRole::Balanced);
            EXPECT_EQ(plan.slices, 5);
            EXPECT_EQ(plan.depth, 2320);
        }

        TEST(Small_GemmDepthSlicePlan, Float32OnSm86IsCutForTheLargeTile)
        {
            // 18 Large tiles against 320 target groups: 18 slices of 41 K tiles of 16 each.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<float>(sm_86(), 256, 1152, 11552, 1, "");

            EXPECT_EQ(plan.role, Kernels::GemmTileRole::Large);
            EXPECT_EQ(plan.slices, 18);
            EXPECT_EQ(plan.depth, 656);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{18 * 256 * 1152 * 4});
        }

        TEST(Small_GemmDepthSlicePlan, Float64OnSm86IsCutForTheLargeTileOfDouble)
        {
            // 72 Large tiles of 64 x 64 against 320 target groups: 5 slices of 289 K tiles of 8 each.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<double>(sm_86(), 256, 1152, 11552, 1, "");

            EXPECT_EQ(plan.role, Kernels::GemmTileRole::Large);
            EXPECT_EQ(plan.slices, 5);
            EXPECT_EQ(plan.depth, 2312);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{5 * 256 * 1152 * 8});
        }

        TEST(Small_GemmDepthSlicePlan, AProductWhoseTilesFillTheDeviceIsNotSliced)
        {
            // 288 Large tiles against 160 groups.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<float>(sm_86(), 1024, 4608, 722, 1, "");

            EXPECT_EQ(plan.slices, 0);
        }

        TEST(Small_GemmDepthSlicePlan, ACSmallerThanEveryBlockIsCutForTheCompactTile)
        {
            // One Compact tile against 320 target groups: 319 slices of 145 K tiles of 16 each.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<float>(sm_86(), 27, 32, 739328, 1, "");

            EXPECT_EQ(plan.role, Kernels::GemmTileRole::Compact);
            EXPECT_EQ(plan.slices, 319);
            EXPECT_EQ(plan.depth, 2320);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{319 * 27 * 32 * 4});
        }

        TEST(Small_GemmDepthSlicePlan, ACNarrowerThanTheLargeBlockIsCutForTheDenseTile)
        {
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<float>(sm_86(), 64, 288, 184832, 1, "");

            EXPECT_EQ(plan.role, Kernels::GemmTileRole::Dense);
        }

        TEST(Small_GemmDepthSlicePlan, APinNamesTheTileOfASmallC)
        {
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<float>(sm_86(), 27, 32, 739328, 1, "Balanced");

            EXPECT_EQ(plan.role, Kernels::GemmTileRole::Balanced);
        }

        TEST(Small_GemmDepthSlicePlan, ADeviceWithoutDedicatedLocalMemoryIsNotSliced)
        {
            EXPECT_EQ(Kernels::plan_gemm_depth_slices<float>(cpu(), 256, 1152, 11552, 1, "").slices,
                      0);
        }

        TEST(Small_GemmDepthSlicePlan, HALFIsSlicedUsingFloatPartials)
        {
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_gemm_depth_slices<sycl::half>(sm_86(), 256, 1152, 11552, 1, "");

            EXPECT_GE(plan.slices, 2);
            EXPECT_EQ(plan.scratch_bytes,
                      static_cast<std::size_t>(plan.slices * 256 * 1152) * sizeof(float));
        }

        TEST(Small_GemmDepthSlicePlan, AHALFProductWhoseTensorCoreTilesFillTheDeviceIsNotSliced)
        {
            // 8 x 16 Tensor Core tiles of 128 x 64 against 80 units.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_joint_matrix_depth_slices(sm_86(), 1024, 1024, 1024, 1,
                                                        large_block(), "");

            EXPECT_EQ(plan.slices, 0);
        }

        TEST(Small_GemmDepthSlicePlan, AHALFProductIsSlicedInWholeTensorCoreSteps)
        {
            // 64 slices by depth: ceil(16400 / 64) = 257 rounds up to 9 steps of 32, 57 slices.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_joint_matrix_depth_slices(sm_86(), 128, 64, 16400, 1,
                                                        large_block(), "");

            EXPECT_EQ(plan.slices, 57);
            EXPECT_EQ(plan.depth, 288);
            EXPECT_EQ(plan.scratch_bytes, std::size_t{57 * 128 * 64 * 4});
        }

        TEST(Small_GemmDepthSlicePlan, ASmallBlockIsSlicedOnItsOwnTilesAndItsOwnLocalMemory)
        {
            // Five 64 x 64 tiles, four groups a unit: 64 slices of 2888 steps, 2912 in steps of 32.
            const Kernels::GemmDepthSlicePlan plan =
                Kernels::plan_joint_matrix_depth_slices(sm_86(), 64, 288, 184832, 1,
                                                        small_block(), "");

            EXPECT_EQ(plan.depth, 2912);
            EXPECT_EQ(plan.slices, 64);
        }

        TEST(Small_GemmDepthSlicePlan, ScratchIsReadyOnlyWhenItHoldsEverySlice)
        {
            const Kernels::GemmDepthSlicePlan plan{2, 256, 1024};
            alignas(16) const float storage[4] = {};

            EXPECT_TRUE(Kernels::depth_slices_are_ready<float>(plan, storage, 1024));
            EXPECT_FALSE(Kernels::depth_slices_are_ready<float>(plan, storage, 1023));
            EXPECT_FALSE(Kernels::depth_slices_are_ready<float>(plan, nullptr, 1024));
            EXPECT_FALSE(Kernels::depth_slices_are_ready<float>(Kernels::GemmDepthSlicePlan{},
                                                                storage, 1024));
        }

        TEST(Small_GemmDepthSlicePlan, ScratchOffItsAlignmentIsNotReady)
        {
            const Kernels::GemmDepthSlicePlan plan{2, 256, 8};
            alignas(16) const float storage[8] = {};

            EXPECT_FALSE(Kernels::depth_slices_are_ready<float>(plan, storage + 1, 8));
            EXPECT_FALSE(Kernels::depth_slices_are_ready<double>(plan, storage + 2, 8));
            EXPECT_TRUE(Kernels::depth_slices_are_ready<double>(plan, storage + 4, 8));
        }

        TEST(Small_GemmDepthSlicePlan, AScalarReadTypeNeedsOnlyItsOwnAlignment)
        {
            EXPECT_EQ(Kernels::depth_slice_scratch_alignment<float>(), 16u);
            EXPECT_EQ(Kernels::depth_slice_scratch_alignment<double>(), 16u);
            EXPECT_EQ(Kernels::depth_slice_scratch_alignment<std::complex<double>>(),
                      alignof(std::complex<double>));
        }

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
