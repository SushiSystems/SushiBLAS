/**************************************************************************/
/* quick_protocol.hpp                                                     */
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
 * @file quick_protocol.hpp
 * @brief Declares the short protocol and the row checks the probe tests share.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <vector>

#include <SushiBLAS/benchmark_harness/property_row.hpp>

#include <ceilings_options.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Returns a protocol short enough for a sweep on a CPU device. */
        [[nodiscard]] inline Ceilings::Options quick_protocol()
        {
            Ceilings::Options options;
            options.runs = 1;
            options.warmup = 0;
            options.warmup_ms = 0.0;
            options.min_span_ms = 0.05;
            options.spread_limit = 10.0;
            options.stream_mib = 1;
            return options;
        }

        /** @brief Returns the smallest value of the rows, or zero for no row. */
        [[nodiscard]] inline double smallest_value(const std::vector<Bench::PropertyRow>& rows)
        {
            const auto least = std::min_element(
                rows.begin(), rows.end(),
                [](const Bench::PropertyRow& left, const Bench::PropertyRow& right)
                { return left.value < right.value; });
            return least == rows.end() ? 0.0 : least->value;
        }
    } // namespace Test
} // namespace SushiBLAS
