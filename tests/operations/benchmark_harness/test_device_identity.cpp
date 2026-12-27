/**************************************************************************/
/* test_device_identity.cpp                                               */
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
 * @file test_device_identity.cpp
 * @brief Tests how a device is named to SYCL and which facts a hardware report needs of it.
 * @author Mustafa Garip
 * @see tests/operations/benchmark_harness/README.md
 */

#include <cstddef>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <sycl/sycl.hpp>

#include <SushiProfiler/json/json_value.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/benchmark_harness/device_identity.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_DeviceIdentity, ABackendIsNamedAsTheSelectorSpellsIt)
        {
            EXPECT_STREQ(Bench::selector_name(sycl::backend::ext_oneapi_level_zero), "level_zero");
            EXPECT_STREQ(Bench::selector_name(sycl::backend::ext_oneapi_cuda), "cuda");
            EXPECT_STREQ(Bench::selector_name(sycl::backend::ext_oneapi_hip), "hip");
            EXPECT_STREQ(Bench::selector_name(sycl::backend::opencl), "opencl");
        }

        TEST(Medium_DeviceIdentity, TheVendorIdIsTheNumberTheDriverGives)
        {
            const sycl::device device = TestEnvironment::queue().get_device();
            const Bench::DeviceIdentity identity = Bench::identify_device(device, "any:0");

            const SushiProfiler::JsonValue* vendor = identity.facts.find("vendor_id");

            ASSERT_NE(vendor, nullptr);
            ASSERT_NE(vendor->as_unsigned(), nullptr);
            EXPECT_EQ(*vendor->as_unsigned(), device.get_info<sycl::info::device::vendor_id>());
        }

        TEST(Medium_DeviceIdentity, TheFactsSayWhetherTheDeviceIsACpu)
        {
            const sycl::device device = TestEnvironment::queue().get_device();
            const Bench::DeviceIdentity identity = Bench::identify_device(device, "any:0");

            const SushiProfiler::JsonValue* is_cpu = identity.facts.find("is_cpu");

            ASSERT_NE(is_cpu, nullptr);
            ASSERT_NE(is_cpu->as_bool(), nullptr);
            EXPECT_EQ(*is_cpu->as_bool(), device.is_cpu());
        }

        TEST(Medium_DeviceIdentity, EveryDeviceOfTheMachineHasItsPlaceAsItsIndex)
        {
            const std::vector<Bench::DeviceIdentity> devices = Bench::identify_devices();

            ASSERT_FALSE(devices.empty());
            for (std::size_t i = 0; i < devices.size(); ++i)
                EXPECT_EQ(devices[i].index, i);
        }
    } // namespace Test
} // namespace SushiBLAS
