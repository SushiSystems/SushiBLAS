/**************************************************************************/
/* compute_probe.hpp                                                      */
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
 * @file compute_probe.hpp
 * @brief Declares ComputeProbe, the multiply-add rate in each element type of a device.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <vector>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <characteristic_probe.hpp>
#include <device_meter.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Measures `compute`, in operations per second, for the element types it is given. */
        class ComputeProbe final : public CharacteristicProbe
        {
            public:
                /** @brief Keeps the element types to measure; one the device lacks is left out. */
                explicit ComputeProbe(std::vector<ComputeKind> kinds) : kinds_(std::move(kinds))
                {

                }

                [[nodiscard]] const char* name() const noexcept override
                {
                    return "compute";
                }

                [[nodiscard]] std::vector<Bench::PropertyRow> measure(DeviceMeter& meter) override
                {
                    std::vector<Bench::PropertyRow> rows;
                    for (const ComputeKind kind : kinds_)
                    {
                        if (!meter.supports(kind))
                            continue;
                        const Measurement measured = meter.measure_compute(kind);
                        if (measured.runs == 0)
                            continue;
                        rows.push_back(rate_row(name(), "FLOP/s", measured));
                        rows.back().dtype = Bench::dtype_name(dtype_of(kind));
                    }
                    return rows;
                }

            private:
                /** @brief Returns the library's name of an element type. */
                [[nodiscard]] static Core::DataType dtype_of(ComputeKind kind) noexcept
                {
                    switch (kind)
                    {
                        case ComputeKind::F16:
                            return Core::DataType::Half;
                        case ComputeKind::F64:
                            return Core::DataType::Float64;
                        case ComputeKind::F32:
                            break;
                    }
                    return Core::DataType::Float32;
                }

                /// @brief The element types to measure.
                std::vector<ComputeKind> kinds_;
        };
    } // namespace Ceilings
} // namespace SushiBLAS
