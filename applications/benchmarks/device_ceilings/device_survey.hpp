/**************************************************************************/
/* device_survey.hpp                                                      */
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
 * @file device_survey.hpp
 * @brief Declares the survey that writes the properties of a device to a result stream.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <exception>
#include <memory>
#include <string>
#include <vector>

#include <SushiBLAS/benchmark_harness/property_row.hpp>
#include <SushiBLAS/benchmark_harness/result_stream.hpp>

#include <access_latency_probe.hpp>
#include <ceilings_options.hpp>
#include <characteristic_probe.hpp>
#include <compute_probe.hpp>
#include <copy_bandwidth_probe.hpp>
#include <device_meter.hpp>
#include <launch_probe.hpp>
#include <matrix_unit_probe.hpp>
#include <read_bandwidth_probe.hpp>
#include <round_trip_probe.hpp>
#include <transfer_probe.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Names the probes of a survey, in the order they run. */
        using ProbeList = std::vector<std::unique_ptr<CharacteristicProbe>>;

        /** @brief Returns the probes of @p survey; none for Survey::None. */
        [[nodiscard]] inline ProbeList probes_of(Survey survey)
        {
            ProbeList probes;
            if (survey == Survey::None)
                return probes;
            if (survey == Survey::Drift)
            {
                probes.push_back(
                    std::make_unique<ComputeProbe>(std::vector<ComputeKind>{ComputeKind::F32}));
                probes.push_back(std::make_unique<CopyBandwidthProbe>(CopySizes::Largest));
                return probes;
            }
            probes.push_back(std::make_unique<ComputeProbe>(
                std::vector<ComputeKind>{ComputeKind::F16, ComputeKind::F32, ComputeKind::F64}));
            probes.push_back(std::make_unique<MatrixUnitProbe>());
            probes.push_back(std::make_unique<CopyBandwidthProbe>(CopySizes::Every));
            probes.push_back(std::make_unique<ReadBandwidthProbe>());
            probes.push_back(std::make_unique<AccessLatencyProbe>());
            probes.push_back(std::make_unique<LaunchProbe>());
            probes.push_back(std::make_unique<RoundTripProbe>());
            probes.push_back(std::make_unique<TransferProbe>(Transfer::Upload));
            probes.push_back(std::make_unique<TransferProbe>(Transfer::Download));
            return probes;
        }

        /**
         * @brief Runs each probe that applies to the device of @p meter and writes its rows to
         *        @p stream; one that fails leaves an error line, and the next one runs.
         */
        inline void run_survey(const ProbeList& probes, DeviceMeter& meter,
                               Bench::ResultStream& stream)
        {
            for (const std::unique_ptr<CharacteristicProbe>& probe : probes)
            {
                try
                {
                    if (!probe->applies_to(meter))
                        continue;
                    const std::vector<Bench::PropertyRow> rows = probe->measure(meter);
                    if (rows.empty())
                        stream.error(std::string(probe->name()) + ": no run could be timed");
                    for (const Bench::PropertyRow& row : rows)
                        stream.property(row);
                }
                catch (const std::exception& failed)
                {
                    stream.error(std::string(probe->name()) + ": " + failed.what());
                }
            }
        }
    } // namespace Ceilings
} // namespace SushiBLAS
