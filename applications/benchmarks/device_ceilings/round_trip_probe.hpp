/**************************************************************************/
/* round_trip_probe.hpp                                                   */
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
 * @file round_trip_probe.hpp
 * @brief Declares RoundTripProbe, the host time of an empty kernel submitted and waited for.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <device_meter.hpp>
#include <host_clock.hpp>
#include <rate_protocol.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Measures `round_trip`, the seconds the host waits for one empty kernel. */
        class RoundTripProbe final : public CharacteristicProbe
        {
            public:
                [[nodiscard]] const char* name() const noexcept override
                {
                    return "round_trip";
                }

                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override
                {
                    sycl::queue& queue = meter.spans().queue();
                    const auto run = [&](std::uint64_t launches)
                    {
                        return host_nanoseconds([&]()
                        {
                            for (std::uint64_t i = 0; i < launches; ++i)
                                queue.single_task([]() {}).wait();
                        });
                    };
                    const Measurement measured = measure_rate(meter.spans().options(), meter.spans().warmer(), run, 1.0);
                    if (measured.runs == 0)
                        return {};
                    return {time_row(name(), measured)};
                }
        };
    } // namespace Ceilings
} // namespace SushiBLAS
