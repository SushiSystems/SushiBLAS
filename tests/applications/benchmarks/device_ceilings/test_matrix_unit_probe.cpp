/**************************************************************************/
/* test_matrix_unit_probe.cpp                                             */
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
 * @file test_matrix_unit_probe.cpp
 * @brief Tests which device MatrixUnitProbe applies to and that its kernel sums right
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <device_meter.hpp>
#include <matrix_unit_probe.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_MatrixUnitProbe, ItAppliesToADeviceWithMatrixUnitsAlone)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());
            const Device::Profile profile =
                Device::profile_for(meter.spans().queue().get_device());

            EXPECT_EQ(Ceilings::MatrixUnitProbe().applies_to(meter),
                      profile.matrix_unit != Device::MatrixUnit::None);
        }

        TEST(Large_MatrixUnitProbe, AKernelOfTheLibrarySumsRightAndHasARateInHalf)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());
            Ceilings::MatrixUnitProbe probe;
            if (!probe.applies_to(meter))
                GTEST_SKIP() << "the device has no matrix units";

            const std::vector<Bench::PropertyRow> rows = probe.measure(meter);

            ASSERT_EQ(rows.size(), std::size_t{1});
            EXPECT_EQ(rows.front().dtype, "HALF");
            EXPECT_GT(rows.front().value, 0.0);
        }
    } // namespace Test
} // namespace SushiBLAS
