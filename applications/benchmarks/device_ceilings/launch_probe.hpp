/**************************************************************************/
/* launch_probe.hpp                                                       */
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
 * @file launch_probe.hpp
 * @brief Declares LaunchProbe, the device time of an empty kernel.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <vector>

#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <device_meter.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Measures `launch`, the seconds an empty kernel takes on the device clock. */
        class LaunchProbe final : public CharacteristicProbe
        {
            public:
                [[nodiscard]] const char* name() const noexcept override
                {
                    return "launch";
                }

                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override
                {
                    constexpr double K_SECONDS_PER_NANOSECOND = 1.0e-9;
                    Bench::PropertyRow row;
                    row.name = name();
                    row.unit = "s";
                    row.value = meter.measure_launch_floor_ns() * K_SECONDS_PER_NANOSECOND;
                    row.samples = {row.value};
                    return {row};
                }
        };
    } // namespace Ceilings
} // namespace SushiBLAS
