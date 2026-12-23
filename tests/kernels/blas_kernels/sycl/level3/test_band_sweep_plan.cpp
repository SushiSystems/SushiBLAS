/**************************************************************************/
/* test_band_sweep_plan.cpp                                               */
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
 * @file test_band_sweep_plan.cpp
 * @brief Tests how plan_band_sweep cuts a banded solve into windows and where it declines.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/band_sweep_plan.hpp>

#include "solve_profiles.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the bytes of a float running value.
            constexpr std::size_t K_FLOAT_BYTES = 4;

            /// @brief Holds the bytes of a double running value.
            constexpr std::size_t K_DOUBLE_BYTES = 8;

            /// @brief Holds the local bytes of a 32-row float window: 32 x 33 terms, 64 values.
            constexpr std::size_t K_FLOAT_WINDOW_BYTES = (32 * 33 + 32) * K_FLOAT_BYTES;

            /// @brief Holds the local bytes of a 64-row double window: 64 x 65 terms, 128 values.
            constexpr std::size_t K_WIDE_DOUBLE_WINDOW_BYTES = (64 * 65 + 64) * K_DOUBLE_BYTES;
        } // namespace

        /// @brief Tests that a band on a 32-wide GPU takes windows of 32 rows, one group a vector.
        TEST(Small_BandSweepPlan, ABandOnAThirtyTwoWideGPUTakesWindowsOfThirtyTwoRows)
        {
            const SK::BandSweepPlan plan = SK::plan_band_sweep(
                gpu_with_local(K_GPU_LOCAL_BYTES), 8192, 8, 3, K_FLOAT_BYTES);

            EXPECT_EQ(plan.rows, 32);
            EXPECT_EQ(plan.streams, 3);
            EXPECT_EQ(plan.local_bytes, K_FLOAT_WINDOW_BYTES);
        }

        /// @brief Tests that a device listing a 64-wide sub-group widens the window to 64 rows.
        TEST(Small_BandSweepPlan, ASixtyFourWideSubGroupWidensTheWindow)
        {
            Device::Profile profile = gpu_with_local(K_GPU_LOCAL_BYTES);
            profile.sub_group_size = 64;

            const SK::BandSweepPlan plan = SK::plan_band_sweep(profile, 8192, 8, 1, K_DOUBLE_BYTES);

            EXPECT_EQ(plan.rows, 64);
            EXPECT_EQ(plan.local_bytes, K_WIDE_DOUBLE_WINDOW_BYTES);
        }

        /// @brief Tests that a band as wide as the window reads one window back, one more two.
        TEST(Small_BandSweepPlan, ABandReadsOneWindowBackUpToTheWindowsRows)
        {
            const SK::BandSweepPlan plan = SK::plan_band_sweep(
                gpu_with_local(K_GPU_LOCAL_BYTES), 8192, 32, 1, K_FLOAT_BYTES);

            EXPECT_TRUE(plan.reads_one_window_back(32));
            EXPECT_FALSE(plan.reads_one_window_back(33));
        }

        /// @brief Tests that a plan that does not run reads no window at all.
        TEST(Small_BandSweepPlan, APlanThatDoesNotRunReadsNoWindow)
        {
            EXPECT_FALSE(SK::BandSweepPlan{}.reads_one_window_back(0));
        }

        /// @brief Tests that a CPU device keeps the serial solve.
        TEST(Small_BandSweepPlan, ACPUDeviceDoesNotSweep)
        {
            EXPECT_FALSE(
                SK::plan_band_sweep(local_profile(true), 8192, 8, 1, K_FLOAT_BYTES).runs());
        }

        /// @brief Tests that a band reaching every earlier row is left to the block sweep.
        TEST(Small_BandSweepPlan, ABandAsWideAsTheTriangleDoesNotSweep)
        {
            EXPECT_FALSE(SK::plan_band_sweep(gpu_with_local(K_GPU_LOCAL_BYTES), 100, 100, 1,
                                             K_FLOAT_BYTES)
                             .runs());
        }

        /// @brief Tests that a window whose local memory exceeds the device's does not sweep.
        TEST(Small_BandSweepPlan, AWindowLargerThanTheLocalMemoryDoesNotSweep)
        {
            EXPECT_FALSE(SK::plan_band_sweep(gpu_with_local(K_FLOAT_WINDOW_BYTES - 1), 8192, 8, 1,
                                             K_FLOAT_BYTES)
                             .runs());
        }

        /// @brief Tests that an empty solve does not sweep.
        TEST(Small_BandSweepPlan, AnEmptySolveDoesNotSweep)
        {
            EXPECT_FALSE(SK::plan_band_sweep(gpu_with_local(K_GPU_LOCAL_BYTES), 0, 0, 1,
                                             K_FLOAT_BYTES)
                             .runs());
        }
    } // namespace Test
} // namespace SushiBLAS
