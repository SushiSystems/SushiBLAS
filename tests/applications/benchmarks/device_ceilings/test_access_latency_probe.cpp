/**************************************************************************/
/* test_access_latency_probe.cpp                                          */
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
 * @file test_access_latency_probe.cpp
 * @brief Tests the cycle AccessLatencyProbe follows and that it times every size.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstddef>
#include <cstdint>
#include <set>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <access_latency_probe.hpp>
#include <device_meter.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_AccessLatencyProbe, ARandomCycleVisitsEveryNodeAndCloses)
        {
            const std::vector<std::uint32_t> next = Ceilings::random_cycle(1000U);

            std::set<std::uint32_t> visited;
            std::uint32_t node = 0;
            for (std::size_t i = 0; i < next.size(); ++i)
            {
                visited.insert(node);
                node = next[node];
            }

            EXPECT_EQ(visited.size(), std::size_t{1000});
            EXPECT_EQ(node, 0U);
        }

        TEST(Medium_AccessLatencyProbe, EveryLoadLatencyIsPositive)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());

            EXPECT_GT(smallest_value(Ceilings::AccessLatencyProbe().measure(meter)), 0.0);
        }
    } // namespace Test
} // namespace SushiBLAS
