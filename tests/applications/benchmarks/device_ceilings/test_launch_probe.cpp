/**************************************************************************/
/* test_launch_probe.cpp                                                  */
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
 * @file test_launch_probe.cpp
 * @brief Tests that LaunchProbe states the launch floor in seconds.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <device_meter.hpp>
#include <launch_probe.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_LaunchProbe, AnEmptyKernelTakesLessThanASecond)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());

            EXPECT_LT(Ceilings::LaunchProbe().measure(meter).at(0).value, 1.0);
        }
    } // namespace Test
} // namespace SushiBLAS
