/**************************************************************************/
/* test_mixed_load.cpp                                                    */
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
 * @file test_mixed_load.cpp
 * @brief Tests that a MixedLoad works the measured device.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <mixed_load.hpp>
#include <span_meter.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Medium_MixedLoad, ABurstTakesTime)
        {
            Ceilings::SpanMeter spans(TestEnvironment::runtime(), quick_protocol());
            Ceilings::MixedLoad load(spans);

            EXPECT_GT(load.run(), 0.0);
        }
    } // namespace Test
} // namespace SushiBLAS
