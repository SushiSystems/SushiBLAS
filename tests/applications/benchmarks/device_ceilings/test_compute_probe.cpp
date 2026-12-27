/**************************************************************************/
/* test_compute_probe.cpp                                                 */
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
 * @file test_compute_probe.cpp
 * @brief Tests which element types ComputeProbe measures and how it names them.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <compute_probe.hpp>
#include <device_meter.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_ComputeProbe, TheRateCarriesTheLibrarysNameOfItsElementType)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());

            const std::vector<Bench::PropertyRow> rows =
                Ceilings::ComputeProbe({Ceilings::ComputeKind::F32}).measure(meter);

            ASSERT_EQ(rows.size(), std::size_t{1});
            EXPECT_EQ(rows.front().dtype, "FLOAT32");
            EXPECT_GT(rows.front().value, 0.0);
        }

        TEST(Medium_ComputeProbe, AnElementTypeTheDeviceLacksHasNoRow)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());

            EXPECT_EQ(Ceilings::ComputeProbe({Ceilings::ComputeKind::F64}).measure(meter).empty(),
                      !meter.supports(Ceilings::ComputeKind::F64));
        }
    } // namespace Test
} // namespace SushiBLAS
