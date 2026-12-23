/**************************************************************************/
/* test_chained_sweep_plan.cpp                                            */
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
 * @file test_chained_sweep_plan.cpp
 * @brief Tests how plan_chained_sweep cuts a solve and how many flags a caller leases for it.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/chained_sweep_plan.hpp>

#include "solve_profiles.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the bytes of a double running value.
            constexpr std::size_t K_DOUBLE_BYTES = 8;

            /// @brief Holds the bytes of a float running value.
            constexpr std::size_t K_FLOAT_BYTES = 4;

            /// @brief Holds the local bytes of one vector's 64-row double block on a 32-wide
            ///        device: two padded squares of 64 x 33 terms and 32 solved values.
            constexpr std::size_t K_DOUBLE_BLOCK_BYTES = (2 * 64 * 33 + 32) * K_DOUBLE_BYTES;

            /// @brief Holds the local bytes of one vector's 32-row double block, of 32 x 33 terms.
            constexpr std::size_t K_SMALL_DOUBLE_BLOCK_BYTES = (2 * 32 * 33 + 32) * K_DOUBLE_BYTES;

            /// @brief Holds the local memory of a card with room for 256 float rows, in bytes.
            constexpr std::size_t K_LARGE_LOCAL_BYTES = 131072;

            /// @brief Holds the local memory an RTX 3080 Ti reports, in bytes.
            constexpr std::size_t K_RTX_3080_TI_LOCAL_BYTES = 101376;

            /// @brief Holds the compute units of an RTX 3080 Ti.
            constexpr std::size_t K_RTX_3080_TI_UNITS = 80;

            /** @brief Returns the hand-built GPU profile with device-scope atomics. */
            [[nodiscard]] Device::Profile sweeping_gpu() noexcept
            {
                Device::Profile profile = gpu_with_local(K_GPU_LOCAL_BYTES);
                profile.supports_device_scope_fold = true;
                return profile;
            }

            /** @brief Returns the profile of an RTX 3080 Ti's local memory and compute units. */
            [[nodiscard]] Device::Profile rtx_3080_ti() noexcept
            {
                Device::Profile profile = sweeping_gpu();
                profile.local_mem_bytes = K_RTX_3080_TI_LOCAL_BYTES;
                profile.compute_units = K_RTX_3080_TI_UNITS;
                return profile;
            }

            /** @brief Answers that the device holds as many groups at once as anyone asks. */
            [[nodiscard]] std::size_t hold_every_group(std::size_t, std::size_t) noexcept
            {
                return std::numeric_limits<std::size_t>::max();
            }

            /** @brief Answers as the driver of an RTX 3080 Ti does: past 48 KiB, one group. */
            [[nodiscard]] std::size_t hold_as_rtx_3080_ti(std::size_t,
                                                          std::size_t local_bytes) noexcept
            {
                return local_bytes <= K_GPU_LOCAL_BYTES ? 160 : 1;
            }

            /** @brief Returns the plan of a kernel no register limit keeps from a full group. */
            [[nodiscard]] SK::ChainedSweepPlan plan_of(const Device::Profile& profile,
                                                       int64_t order, int64_t vectors,
                                                       int64_t batches, std::size_t wide_bytes)
            {
                return SK::plan_chained_sweep(profile, profile.max_work_group_size, order, vectors,
                                              batches, wide_bytes, hold_every_group);
            }
        } // namespace

        /// @brief Tests that a double solve takes blocks of 64 rows.
        TEST(Small_ChainedSweepPlan, ADoubleSolveTakesBlocksOfSixtyFourRows)
        {
            const SK::ChainedSweepPlan plan = plan_of(sweeping_gpu(), 100, 1, 1, K_DOUBLE_BYTES);

            EXPECT_EQ(plan.rows, 64);
            EXPECT_EQ(plan.blocks, 2);
        }

        /// @brief Tests that a float solve takes blocks of 128 rows.
        TEST(Small_ChainedSweepPlan, AFloatSolveTakesBlocksOf128Rows)
        {
            const SK::ChainedSweepPlan plan = plan_of(sweeping_gpu(), 300, 1, 1, K_FLOAT_BYTES);

            EXPECT_EQ(plan.rows, 128);
            EXPECT_EQ(plan.blocks, 3);
        }

        /// @brief Tests that 128 KiB of local memory, twice what 128 rows leave room for, takes
        ///        blocks of 256 float rows.
        TEST(Small_ChainedSweepPlan, ALargerLocalMemoryTakesLargerBlocks)
        {
            Device::Profile profile = sweeping_gpu();
            profile.local_mem_bytes = K_LARGE_LOCAL_BYTES;

            const SK::ChainedSweepPlan plan = plan_of(profile, 1000, 1, 1, K_FLOAT_BYTES);

            EXPECT_EQ(plan.rows, 256);
            EXPECT_EQ(plan.blocks, 4);
        }

        /// @brief Tests that a kernel limited to 128 items keeps blocks of 128 rows in any memory.
        TEST(Small_ChainedSweepPlan, AKernelLimitedTo128ItemsTakesBlocksOf128Rows)
        {
            Device::Profile profile = sweeping_gpu();
            profile.local_mem_bytes = K_LARGE_LOCAL_BYTES;

            const SK::ChainedSweepPlan plan =
                SK::plan_chained_sweep(profile, 128, 1000, 1, 1, K_FLOAT_BYTES, hold_every_group);

            EXPECT_EQ(plan.rows, 128);
        }

        /// @brief Tests that a block too large for a group on every compute unit is halved.
        TEST(Small_ChainedSweepPlan, ABlockThatLeavesComputeUnitsIdleIsHalved)
        {
            const SK::ChainedSweepPlan plan = SK::plan_chained_sweep(
                rtx_3080_ti(), 1024, 4096, 1, 1, K_FLOAT_BYTES, hold_as_rtx_3080_ti);

            EXPECT_EQ(plan.rows, 128);
        }

        /// @brief Tests that vectors which leave compute units idle go to further groups.
        TEST(Small_ChainedSweepPlan, VectorsThatLeaveComputeUnitsIdleRunInMoreGroups)
        {
            const auto one_vector_a_unit = [](std::size_t items, std::size_t)
            {
                return items <= 128 ? K_RTX_3080_TI_UNITS : std::size_t{1};
            };

            const SK::ChainedSweepPlan plan = SK::plan_chained_sweep(
                rtx_3080_ti(), 1024, 4096, 8, 1, K_FLOAT_BYTES, one_vector_a_unit);

            EXPECT_EQ(plan.rows, 128);
            EXPECT_EQ(plan.group_vectors, 1);
        }

        /// @brief Tests that a device no block fills takes the least block, one chunk of rows.
        TEST(Small_ChainedSweepPlan, ADeviceNoBlockFillsTakesTheLeastBlock)
        {
            const auto one_group = [](std::size_t, std::size_t)
            {
                return std::size_t{1};
            };

            const SK::ChainedSweepPlan plan = SK::plan_chained_sweep(
                rtx_3080_ti(), 1024, 4096, 1, 1, K_FLOAT_BYTES, one_group);

            EXPECT_EQ(plan.rows, 32);
        }

        /// @brief Tests that a block halves its rows until its squares fit the local memory.
        TEST(Small_ChainedSweepPlan, ABlockShrinksToTheLocalMemory)
        {
            Device::Profile profile = sweeping_gpu();
            profile.local_mem_bytes = K_DOUBLE_BLOCK_BYTES - 1;

            const SK::ChainedSweepPlan plan = plan_of(profile, 100, 1, 1, K_DOUBLE_BYTES);

            EXPECT_EQ(plan.rows, 32);
        }

        /// @brief Tests that twenty double vectors are solved two a group, in ten groups.
        TEST(Small_ChainedSweepPlan, TwentyDoubleVectorsRunTwoAGroup)
        {
            const SK::ChainedSweepPlan plan = plan_of(sweeping_gpu(), 100, 20, 1, K_DOUBLE_BYTES);

            EXPECT_EQ(plan.group_vectors, 2);
            EXPECT_EQ(plan.vector_groups, 10);
        }

        /// @brief Tests that a card with fast FLOAT64 units solves four double vectors a group.
        TEST(Small_ChainedSweepPlan, ACardWithFastDoublesSolvesFourDoubleVectorsAGroup)
        {
            Device::Profile profile = sweeping_gpu();
            profile.architecture = Device::Architecture::NvidiaSm80;

            const SK::ChainedSweepPlan plan = plan_of(profile, 100, 20, 1, K_DOUBLE_BYTES);

            EXPECT_EQ(plan.group_vectors, 4);
            EXPECT_EQ(plan.vector_groups, 5);
        }

        /// @brief Tests that nine float vectors are solved four a group, in three groups.
        TEST(Small_ChainedSweepPlan, NineFloatVectorsRunFourAGroup)
        {
            const SK::ChainedSweepPlan plan = plan_of(sweeping_gpu(), 100, 9, 1, K_FLOAT_BYTES);

            EXPECT_EQ(plan.group_vectors, 4);
            EXPECT_EQ(plan.vector_groups, 3);
        }

        /// @brief Tests that a group of 64 work-items solves one vector of 64 rows at a time.
        TEST(Small_ChainedSweepPlan, ASixtyFourItemGroupSolvesOneVectorAtATime)
        {
            Device::Profile profile = sweeping_gpu();
            profile.max_work_group_size = 64;

            const SK::ChainedSweepPlan plan = plan_of(profile, 100, 5, 1, K_DOUBLE_BYTES);

            EXPECT_EQ(plan.rows, 64);
            EXPECT_EQ(plan.group_vectors, 1);
        }

        /// @brief Tests that a kernel limited to 384 items solves three 128-row vectors a group.
        TEST(Small_ChainedSweepPlan, AKernelLimitedTo384ItemsSolvesThreeFloatVectorsAGroup)
        {
            const SK::ChainedSweepPlan plan =
                SK::plan_chained_sweep(sweeping_gpu(), 384, 100, 8, 1, K_FLOAT_BYTES,
                                       hold_every_group);

            EXPECT_EQ(plan.rows, 128);
            EXPECT_EQ(plan.group_vectors, 3);
        }

        /// @brief Tests that a kernel the device cannot build, with no items, runs no sweep.
        TEST(Small_ChainedSweepPlan, AKernelWithoutItemsRunsNoSweep)
        {
            const SK::ChainedSweepPlan plan = SK::plan_chained_sweep(
                sweeping_gpu(), 0, 100, 1, 1, K_DOUBLE_BYTES, hold_every_group);

            EXPECT_FALSE(plan.runs());
        }

        /// @brief Tests that the tickets count one per block of every vector group of every entry.
        TEST(Small_ChainedSweepPlan, TheTicketsCountEveryBlockOfEveryVectorGroupOfEveryEntry)
        {
            const SK::ChainedSweepPlan plan = plan_of(sweeping_gpu(), 100, 20, 2, K_DOUBLE_BYTES);

            // 2 blocks of 10 vector groups of 2 entries.
            EXPECT_EQ(plan.tickets(), std::size_t{40});
        }

        /// @brief Tests that the flags count one per eight steps of every vector.
        TEST(Small_ChainedSweepPlan, TheFlagsCountEveryEightStepsOfEveryVector)
        {
            const SK::ChainedSweepPlan plan = plan_of(sweeping_gpu(), 100, 20, 2, K_DOUBLE_BYTES);

            // 13 flags of 20 vectors of 2 entries.
            EXPECT_EQ(plan.flags(), std::size_t{520});
        }

        /// @brief Tests that a group holds two squares with padded rows and the solved values.
        TEST(Small_ChainedSweepPlan, AGroupHoldsTwoPaddedSquaresAndItsSolvedValues)
        {
            const SK::ChainedSweepPlan plan = plan_of(sweeping_gpu(), 100, 1, 1, K_DOUBLE_BYTES);

            EXPECT_EQ(plan.local_bytes, K_DOUBLE_BLOCK_BYTES);
        }

        /// @brief Tests that one byte less local memory than the least block needs runs no sweep.
        TEST(Small_ChainedSweepPlan, OneByteTooLittleLocalMemoryRunsNoSweep)
        {
            Device::Profile profile = sweeping_gpu();
            profile.local_mem_bytes = K_SMALL_DOUBLE_BLOCK_BYTES - 1;

            EXPECT_FALSE(plan_of(profile, 100, 1, 1, K_DOUBLE_BYTES).runs());
        }

        /// @brief Tests that a device without device-scope atomics runs no sweep.
        TEST(Small_ChainedSweepPlan, ADeviceWithoutDeviceScopeAtomicsRunsNoSweep)
        {
            const SK::ChainedSweepPlan plan =
                plan_of(gpu_with_local(K_GPU_LOCAL_BYTES), 100, 1, 1, K_DOUBLE_BYTES);

            EXPECT_FALSE(plan.runs());
        }

        /// @brief Tests that a device listing a sub-group wider than 64 runs no sweep.
        TEST(Small_ChainedSweepPlan, ASubGroupWiderThanSixtyFourRunsNoSweep)
        {
            Device::Profile profile = sweeping_gpu();
            profile.sub_group_size = 128;

            EXPECT_FALSE(plan_of(profile, 100, 1, 1, K_DOUBLE_BYTES).runs());
        }

        /// @brief Tests that 32 vectors, where the product update starts, run no sweep.
        TEST(Small_ChainedSweepPlan, ThirtyTwoVectorsRunNoSweep)
        {
            EXPECT_FALSE(plan_of(sweeping_gpu(), 100, 32, 1, K_DOUBLE_BYTES).runs());
        }

        /// @brief Tests that the bound counts a flag per eight steps of each vector of each entry.
        TEST(Small_ChainedSweepFlagBound, CountsAFlagPerEightStepsOfEveryVectorOfEveryEntry)
        {
            EXPECT_EQ(SK::chained_sweep_flag_bound(100, 3, 2), std::size_t{78});
        }

        /// @brief Tests that a shape no sweep runs, 32 vectors, leases no flag.
        TEST(Small_ChainedSweepFlagBound, ThirtyTwoVectorsLeaseNoFlag)
        {
            EXPECT_EQ(SK::chained_sweep_flag_bound(100, 32, 1), std::size_t{0});
        }

        /// @brief Tests that an empty triangle leases no flag.
        TEST(Small_ChainedSweepFlagBound, AnEmptyTriangleLeasesNoFlag)
        {
            EXPECT_EQ(SK::chained_sweep_flag_bound(0, 1, 1), std::size_t{0});
        }

        /// @brief Tests that the flag of a chunk covers the chunk's last step.
        TEST(Small_ChainedSweepFlag, TheFlagOfAChunkCoversItsLastStep)
        {
            EXPECT_EQ(SK::chained_sweep_flag(32), 3);
            EXPECT_EQ(SK::chained_sweep_flag(33), 4);
        }

        /// @brief Tests that a flag is complete at its eighth step or at the triangle's end.
        TEST(Small_ChainedSweepFlag, IsCompleteAtItsEighthStepOrAtTheEnd)
        {
            EXPECT_TRUE(SK::completes_chained_sweep_flag(8, 100));
            EXPECT_FALSE(SK::completes_chained_sweep_flag(4, 100));
            EXPECT_TRUE(SK::completes_chained_sweep_flag(100, 100));
        }
    } // namespace Test
} // namespace SushiBLAS
