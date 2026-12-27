/**************************************************************************/
/* copy_bandwidth_probe.hpp                                               */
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
 * @file copy_bandwidth_probe.hpp
 * @brief Declares CopyBandwidthProbe, the rate of a copy larger than every cache.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <cstdint>
#include <vector>

#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <copy_rate.hpp>
#include <device_meter.hpp>
#include <working_set_sizes.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Names the working sets a copy is measured over. */
        enum class CopySizes : std::uint8_t
        {
            Largest, /**< The set of the copy ceiling alone. */
            Every    /**< Every size of a sweep up to it. */
        };

        /**
         * @brief Measures `copy_bandwidth`, in bytes read plus bytes written per second, at each
         *        working-set size; a set counts both buffers.
         */
        class CopyBandwidthProbe final : public CharacteristicProbe
        {
            public:
                /** @brief Keeps which working sets to measure. */
                explicit CopyBandwidthProbe(CopySizes sizes) noexcept : sizes_(sizes)
                {

                }

                [[nodiscard]] const char* name() const noexcept override
                {
                    return "copy_bandwidth";
                }

                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override
                {
                    const std::uint64_t largest = meter.copy_set_bytes();
                    const std::vector<std::uint64_t> sizes =
                        sizes_ == CopySizes::Every ? working_set_sizes(largest)
                                                   : std::vector<std::uint64_t>{largest};
                    std::vector<Bench::PropertyRow> rows;
                    for (const std::uint64_t bytes : sizes)
                    {
                        const Measurement measured = measure_copy(meter.spans(), bytes);
                        if (measured.runs == 0)
                            continue;
                        rows.push_back(rate_row(name(), "B/s", measured));
                        rows.back().size = bytes;
                    }
                    return rows;
                }

            private:
                /// @brief The working sets to measure.
                CopySizes sizes_;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
