/**************************************************************************/
/* test_solve_launch.cpp                                                  */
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
 * @file test_solve_launch.cpp
 * @brief Tests the choice of how a block's solve is launched, and whether a one-vector update fuses.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/solve_launch.hpp>

#include "solve_profiles.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a block's solve and whether it is expected to run as work-groups. */
            struct GroupRow
            {
                bool cpu;               /**< Whether the device is the CPU profile. */
                int64_t streams;        /**< Independent substitutions. */
                int64_t width;          /**< Steps of the block. */
                std::size_t wide_bytes; /**< Bytes of one running value. */
                bool by_group;          /**< The expected answer. */
            };

            /// @brief Names a row after its device, its streams, its width and its value size.
            [[nodiscard]] std::string group_row_name(const ::testing::TestParamInfo<GroupRow>& info)
            {
                return std::string(info.param.cpu ? "Cpu" : "Gpu") + "Streams" +
                       std::to_string(static_cast<std::size_t>(info.param.streams)) + "Width" +
                       std::to_string(static_cast<std::size_t>(info.param.width)) + "Bytes" +
                       std::to_string(info.param.wide_bytes);
            }
        } // namespace

        /// @brief Asks whether a block's solve runs as work-groups, one device and block at a time.
        class Small_TriangularPlanGroupSolve : public ::testing::TestWithParam<GroupRow> {};

        /// @brief Tests that a block is solved by work-groups only where one group holds it, its values fit the local budget and every group is resident.
        TEST_P(Small_TriangularPlanGroupSolve, RunsByGroupOnlyWhereTheGroupsFit)
        {
            EXPECT_EQ(GetParam().by_group,
                      Kernels::SYCL::solves_block_by_group(local_profile(GetParam().cpu),
                                                           GetParam().streams, GetParam().width,
                                                           GetParam().wide_bytes));
        }

        // 1280 groups of 128 fill 163840 resident slots; 752 values of 64 bytes fill the 48128-byte budget.
        INSTANTIATE_TEST_SUITE_P(Blocks, Small_TriangularPlanGroupSolve,
                                 ::testing::Values(GroupRow{false, 1, 128, 8, true},
                                                   GroupRow{true, 1, 128, 8, false},
                                                   GroupRow{false, 1, 1, 8, false},
                                                   GroupRow{false, 0, 128, 8, false},
                                                   GroupRow{false, 1, 1024, 8, true},
                                                   GroupRow{false, 1, 1025, 8, false},
                                                   GroupRow{false, 1, 1024, 64, false},
                                                   GroupRow{false, 1, 752, 64, true},
                                                   GroupRow{false, 1, 753, 64, false},
                                                   GroupRow{false, 1280, 128, 8, true},
                                                   GroupRow{false, 1281, 128, 8, false}),
                                 group_row_name);

        namespace
        {
            /** @brief Holds a block's solve and the launch policy it is expected to take. */
            struct LaunchRow
            {
                bool cpu;                           /**< Whether the device is the CPU profile. */
                int64_t streams;                    /**< Independent substitutions. */
                int64_t width;                      /**< Steps of the block. */
                std::size_t bytes;                  /**< Bytes of one value and of one coefficient. */
                Kernels::SYCL::SolveLaunch launch;  /**< The expected policy. */
            };

            /// @brief Names a row after its device, its streams, its width and its value size.
            [[nodiscard]] std::string launch_row_name(const ::testing::TestParamInfo<LaunchRow>& info)
            {
                return std::string(info.param.cpu ? "Cpu" : "Gpu") + "Streams" +
                       std::to_string(static_cast<std::size_t>(info.param.streams)) + "Width" +
                       std::to_string(static_cast<std::size_t>(info.param.width)) + "Bytes" +
                       std::to_string(info.param.bytes);
            }
        } // namespace

        /// @brief Chooses the launch policy of a block's solve, one device and block at a time.
        class Small_TriangularPlanSolveLaunch : public ::testing::TestWithParam<LaunchRow> {};

        /// @brief Tests that a block is solved by groups where they fit, by lanes where the streams exceed the slots and a row fits, and serially otherwise.
        TEST_P(Small_TriangularPlanSolveLaunch, ChoosesGroupsThenLanesThenTheSerialSolve)
        {
            const LaunchRow& row = GetParam();
            EXPECT_EQ(row.launch,
                      Kernels::SYCL::choose_solve_launch(local_profile(row.cpu), row.streams,
                                                         row.width, row.bytes, row.bytes));
        }

        // 1280 groups of 128 fill the 163840 slots; a row of 6016 doubles fills the 48128-byte budget.
        INSTANTIATE_TEST_SUITE_P(
            Blocks, Small_TriangularPlanSolveLaunch,
            ::testing::Values(LaunchRow{false, 1280, 128, 8, Kernels::SYCL::SolveLaunch::Group},
                              LaunchRow{false, 1281, 128, 8, Kernels::SYCL::SolveLaunch::Lanes},
                              LaunchRow{false, 4097, 128, 8, Kernels::SYCL::SolveLaunch::Lanes},
                              LaunchRow{true, 4097, 128, 8, Kernels::SYCL::SolveLaunch::Serial},
                              LaunchRow{false, 100, 2048, 8, Kernels::SYCL::SolveLaunch::Lanes},
                              LaunchRow{false, 31, 8192, 8, Kernels::SYCL::SolveLaunch::Serial},
                              LaunchRow{false, 100, 6016, 8, Kernels::SYCL::SolveLaunch::Lanes},
                              LaunchRow{false, 100, 6017, 8, Kernels::SYCL::SolveLaunch::Serial},
                              LaunchRow{false, 1, 1024, 8, Kernels::SYCL::SolveLaunch::Group},
                              LaunchRow{false, 1, 1024, 24, Kernels::SYCL::SolveLaunch::Serial}),
            launch_row_name);

        namespace
        {
            /** @brief Holds a one-vector solve and whether its update is expected to fuse. */
            struct FuseRow
            {
                bool cpu;         /**< Whether the device is the CPU profile. */
                int64_t streams;  /**< Independent substitutions. */
                int64_t blocks;   /**< Blocks of the plan. */
                int64_t width;    /**< Steps of one block. */
                bool fuses;       /**< The expected answer. */
            };

            /// @brief Names a row after its device, its streams, its blocks and its width.
            [[nodiscard]] std::string fuse_row_name(const ::testing::TestParamInfo<FuseRow>& info)
            {
                return std::string(info.param.cpu ? "Cpu" : "Gpu") + "Streams" +
                       std::to_string(static_cast<std::size_t>(info.param.streams)) + "Blocks" +
                       std::to_string(static_cast<std::size_t>(info.param.blocks)) + "Width" +
                       std::to_string(static_cast<std::size_t>(info.param.width));
            }
        } // namespace

        /// @brief Asks whether a solve fuses its updates into its solves, one solve at a time.
        class Small_TriangularPlanFusion : public ::testing::TestWithParam<FuseRow> {};

        /// @brief Tests that only a one-vector solve of several blocks whose group solve the device takes fuses.
        TEST_P(Small_TriangularPlanFusion, FusesOnlyAOneVectorSolveOfSeveralGroupBlocks)
        {
            const FuseRow& row = GetParam();
            EXPECT_EQ(row.fuses,
                      Kernels::SYCL::fuses_vector_update(local_profile(row.cpu), row.streams,
                                                         row.blocks, row.width, 8, 8));
        }

        INSTANTIATE_TEST_SUITE_P(Solves, Small_TriangularPlanFusion,
                                 ::testing::Values(FuseRow{false, 1, 32, 128, true},
                                                   FuseRow{false, 2, 32, 128, false},
                                                   FuseRow{false, 1, 1, 128, false},
                                                   FuseRow{true, 1, 32, 128, false},
                                                   FuseRow{false, 1, 32, 2048, false}),
                                 fuse_row_name);
    } // namespace Test
} // namespace SushiBLAS
