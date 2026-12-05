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
    } // namespace Test
} // namespace SushiBLAS
