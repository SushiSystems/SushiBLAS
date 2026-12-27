/**************************************************************************/
/* characteristic_probe.hpp                                               */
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
 * @file characteristic_probe.hpp
 * @brief Declares CharacteristicProbe, one property of a device that a survey measures.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <string>
#include <utility>
#include <vector>

#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <rate_protocol.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        class DeviceMeter;

        /** @brief Measures one property of a device; a survey runs a list of them. */
        class CharacteristicProbe
        {
            public:
                virtual ~CharacteristicProbe() = default;

                /** @brief Returns the property's name, as the result stream spells it. */
                [[nodiscard]] virtual const char* name() const noexcept = 0;

                /** @brief Returns whether the device of @p meter has the property at all. */
                [[nodiscard]] virtual bool applies_to(DeviceMeter& meter) const
                {
                    static_cast<void>(meter);
                    return true;
                }

                /**
                 * @brief Measures the property on the device of @p meter.
                 * @pre applies_to holds for @p meter.
                 * @return One row for each element type or size; none when it could not be timed.
                 */
                [[nodiscard]] virtual std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) = 0;
        };

        /** @brief Returns the row of a rate, such as bytes per second. */
        [[nodiscard]] inline Bench::PropertyRow rate_row(std::string name, std::string unit,
                                                         const Measurement& measured)
        {
            Bench::PropertyRow row;
            row.name = std::move(name);
            row.unit = std::move(unit);
            row.value = measured.rate;
            row.samples = measured.samples;
            return row;
        }

        /**
         * @brief Returns the row of the seconds one step takes, from the steps per second.
         * @pre measured.rate is above zero.
         */
        [[nodiscard]] inline Bench::PropertyRow time_row(std::string name,
                                                         const Measurement& measured)
        {
            Bench::PropertyRow row = rate_row(std::move(name), "s", measured);
            row.value = 1.0 / measured.rate;
            for (double& sample : row.samples)
                sample = 1.0 / sample;
            return row;
        }
    } // namespace Ceilings
} // namespace SushiBLAS
