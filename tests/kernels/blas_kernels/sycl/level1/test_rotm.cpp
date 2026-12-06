/**************************************************************************/
/* test_rotm.cpp                                                          */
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
 * @file test_rotm.cpp
 * @brief Tests the SYCL rotm against the reference rotm under every flag on the host device.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/rotm.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/rotm.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The vector length.
        constexpr int64_t K_LENGTH = 1000;

        /// @brief Names a row after its flag.
        static std::string flag_name(const ::testing::TestParamInfo<float>& info)
        {
            const bool negative = info.param < 0.0f;
            return (negative ? "Minus" : "Plus") +
                   std::to_string(static_cast<std::size_t>(negative ? -info.param : info.param));
        }

        /// @brief Runs rotm on the host CPU queue, one flag at a time.
        class Medium_SYCLRotm : public HostDeviceTest, public ::testing::WithParamInterface<float>
        {

        };

        /// @brief Tests that the SYCL rotm matches the reference under one flag.
        TEST_P(Medium_SYCLRotm, MatchesTheReferenceUnderEveryFlag)
        {
            const std::vector<float> param{GetParam(), 2.0f, -1.0f, 3.0f, -2.0f};
            std::vector<float> x = small_integers<float>(K_LENGTH, 1);
            std::vector<float> y = small_integers<float>(K_LENGTH, 2);
            SharedArray<float> device_x(queue(), x);
            SharedArray<float> device_y(queue(), y);
            const SharedArray<float> device_param(queue(), param);

            Kernels::SYCL::rotm<float>(queue(), K_LENGTH / 2, device_x.get(), 2, device_y.get(),
                                       2, device_param.get(), {}).wait();
            Kernels::Reference::rotm<float>(K_LENGTH / 2, x.data(), 2, y.data(), 2, param.data());

            EXPECT_EQ(device_x.values(), x);
            EXPECT_EQ(device_y.values(), y);
        }

        INSTANTIATE_TEST_SUITE_P(Flags, Medium_SYCLRotm,
                                 ::testing::Values(-2.0f, -1.0f, 0.0f, 1.0f), flag_name);

        /// @brief One flag value with the pairs it must produce from x = 1..4 and y = 5..8.
        struct RotmFlagRow
        {
            float flag;                     /**< The flag in param[0]. */
            std::vector<float> expected_x;  /**< The x vector after rotm. */
            std::vector<float> expected_y;  /**< The y vector after rotm. */
        };

        /// @brief Names a row after its flag.
        static std::string row_name(const ::testing::TestParamInfo<RotmFlagRow>& info)
        {
            const bool negative = info.param.flag < 0.0f;
            return (negative ? "Minus" : "Plus") +
                   std::to_string(static_cast<std::size_t>(negative ? -info.param.flag
                                                                    : info.param.flag));
        }

        /// @brief Runs rotm on the host CPU queue, one flag at a time.
        class Medium_SYCLRotmFlags : public HostDeviceTest,
                                     public ::testing::WithParamInterface<RotmFlagRow>
        {
            protected:
            /// @brief Returns param with H = [[2, 3], [4, -2]] in the order flag, h11, h21, h12, h22.
            static std::vector<float> param_for(float flag)
            {
                return {flag, 2.0f, 4.0f, 3.0f, -2.0f};
            }
        };

        /**
         * @brief Tests that rotm with both increments 1 gives the hand-worked pairs.
         *
         * The pairs (w, z) are (1, 5), (2, 6), (3, 7), (4, 8); flag -1 gives
         * (2w + 3z, 4w - 2z), flag 0 gives (w + 3z, 4w + z), flag 1 gives (2w + z, -w - 2z).
         */
        TEST_P(Medium_SYCLRotmFlags, ContiguousGivesTheHandWorkedPairs)
        {
            SharedArray<float> device_x(queue(), std::vector<float>{1.0f, 2.0f, 3.0f, 4.0f});
            SharedArray<float> device_y(queue(), std::vector<float>{5.0f, 6.0f, 7.0f, 8.0f});
            const SharedArray<float> device_param(queue(), param_for(GetParam().flag));

            Kernels::SYCL::rotm<float>(queue(), 4, device_x.get(), 1, device_y.get(), 1,
                                       device_param.get(), {}).wait();

            EXPECT_EQ(device_x.values(), GetParam().expected_x);
            EXPECT_EQ(device_y.values(), GetParam().expected_y);
        }

        /// @brief Tests that rotm with both increments 2 gives the same pairs and leaves the gaps alone.
        TEST_P(Medium_SYCLRotmFlags, StridedGivesTheHandWorkedPairs)
        {
            SharedArray<float> device_x(queue(), std::vector<float>{1.0f, 99.0f, 2.0f, 99.0f, 3.0f,
                                                                    99.0f, 4.0f, 99.0f});
            SharedArray<float> device_y(queue(), std::vector<float>{5.0f, 99.0f, 6.0f, 99.0f, 7.0f,
                                                                    99.0f, 8.0f, 99.0f});
            const SharedArray<float> device_param(queue(), param_for(GetParam().flag));
            const RotmFlagRow& row = GetParam();

            Kernels::SYCL::rotm<float>(queue(), 4, device_x.get(), 2, device_y.get(), 2,
                                       device_param.get(), {}).wait();

            EXPECT_EQ(device_x.values(),
                      (std::vector<float>{row.expected_x[0], 99.0f, row.expected_x[1], 99.0f,
                                          row.expected_x[2], 99.0f, row.expected_x[3], 99.0f}));
            EXPECT_EQ(device_y.values(),
                      (std::vector<float>{row.expected_y[0], 99.0f, row.expected_y[1], 99.0f,
                                          row.expected_y[2], 99.0f, row.expected_y[3], 99.0f}));
        }

        INSTANTIATE_TEST_SUITE_P(
            Flags, Medium_SYCLRotmFlags,
            ::testing::Values(
                RotmFlagRow{-2.0f, {1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}},
                RotmFlagRow{-1.0f, {17.0f, 22.0f, 27.0f, 32.0f}, {-6.0f, -4.0f, -2.0f, 0.0f}},
                RotmFlagRow{0.0f, {16.0f, 20.0f, 24.0f, 28.0f}, {9.0f, 14.0f, 19.0f, 24.0f}},
                RotmFlagRow{1.0f, {7.0f, 10.0f, 13.0f, 16.0f}, {-11.0f, -14.0f, -17.0f, -20.0f}}),
            row_name);
    } // namespace Test
} // namespace SushiBLAS
