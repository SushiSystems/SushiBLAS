/**************************************************************************/
/* test_device_array.cpp                                                  */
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
 * @file test_device_array.cpp
 * @brief Tests that a benchmark's device array is aligned and holds its fill value.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/benchmark_harness/device_array.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_DeviceArray, EveryElementHoldsTheFillValue)
        {
            sycl::queue& queue = TestEnvironment::queue();
            const Bench::DeviceArray<float> array(queue, 5, 1.5F);
            std::array<float, 5> read{};

            queue.memcpy(read.data(), array.get(), sizeof(read)).wait();

            EXPECT_EQ(read, (std::array<float, 5>{1.5F, 1.5F, 1.5F, 1.5F, 1.5F}));
        }

        TEST(Medium_DeviceArray, TheFirstElementIsAligned)
        {
            const Bench::DeviceArray<unsigned char> array(TestEnvironment::queue(), 1, 0);

            EXPECT_EQ(reinterpret_cast<std::uintptr_t>(array.get()) %
                          Bench::K_DEVICE_ARRAY_ALIGNMENT,
                      std::uintptr_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS
