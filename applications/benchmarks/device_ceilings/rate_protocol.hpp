/**************************************************************************/
/* rate_protocol.hpp                                                      */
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
 * @file rate_protocol.hpp
 * @brief Declares measure_rate, the protocol every rate of device_ceilings is taken by.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <algorithm>
#include <cstdint>
#include <utility>
#include <vector>

#include <SushiBLAS/benchmark_harness/device_warmer.hpp>

#include <ceilings_options.hpp>
#include <ceilings_statistics.hpp>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Holds one measured rate with its spread and how many runs it is the median of. */
        struct Measurement
        {
            double rate = 0.0;           /**< Work per second, from the median time. */
            double spread = 0.0;         /**< (maximum - minimum) / median of the timed runs. */
            std::uint32_t runs = 0;      /**< Timed runs the median is of; 0 when none was timed. */
            bool within_limit = false;   /**< Whether the spread stayed at or below the limit. */
            std::vector<double> samples; /**< The rate of each timed run. */
        };

        namespace Detail
        {
            /** @brief Holds how many rounds the scale may grow for. */
            inline constexpr int K_SCALE_ROUNDS = 24;

            /** @brief Holds how often a measurement above the spread limit is taken in all. */
            inline constexpr int K_ATTEMPTS = 3;

            /** @brief Returns the scale at which @p run takes at least the protocol's minimum. */
            template<typename Run>
            [[nodiscard]] std::uint64_t scale_of(const Options& options, Run& run,
                                                 std::uint64_t scale)
            {
                const double minimum_ns = options.min_span_ms * 1.0e6;
                for (int round = 0; round < K_SCALE_ROUNDS; ++round)
                {
                    const double span = static_cast<double>(run(scale));
                    if (span >= minimum_ns * 1.2)
                        break;
                    const double wanted = span > 0.0 ? minimum_ns * 1.5 / span : 2.0;
                    scale = static_cast<std::uint64_t>(static_cast<double>(scale) *
                                                       std::max(2.0, wanted));
                }
                return scale;
            }

            /** @brief Makes the warm-up and the timed runs once; a zero median is no run. */
            template<typename Run>
            [[nodiscard]] Measurement attempt(const Options& options, Bench::DeviceWarmer* warmer,
                                              Run& run, std::uint64_t scale, double work)
            {
                constexpr double K_SECONDS_PER_NANOSECOND = 1.0e-9;
                Bench::warm_device(warmer);
                for (std::uint32_t i = 0; i < options.warmup; ++i)
                    static_cast<void>(run(scale));

                std::vector<double> seconds;
                seconds.reserve(options.runs);
                for (std::uint32_t i = 0; i < options.runs; ++i)
                    seconds.push_back(static_cast<double>(run(scale)) * K_SECONDS_PER_NANOSECOND);

                Measurement measured;
                const RunStatistics statistics = summarize(seconds);
                if (statistics.median <= 0.0)
                    return measured;
                measured.rate = work / statistics.median;
                measured.spread = statistics.spread;
                measured.runs = options.runs;
                measured.within_limit = statistics.spread <= options.spread_limit;
                for (const double one : seconds)
                    if (one > 0.0)
                        measured.samples.push_back(work / one);
                return measured;
            }
        } // namespace Detail

        /** @brief Returns the measurement with the higher rate. */
        [[nodiscard]] inline Measurement faster(Measurement left, Measurement right)
        {
            return right.rate > left.rate ? right : left;
        }

        /**
         * @brief Scales the work of @p run to the protocol's minimum, times it up to three times
         *        and returns the steadiest one the device kept its speed in, if there is any.
         * @param warmer Works the device before the scaling and around each attempt; or null.
         * @param run Callable `(std::uint64_t scale) -> std::uint64_t` that returns nanoseconds.
         * @param work_per_scale Operations, bytes or steps one unit of scale does.
         * @param first_scale The scale of the first try; at least 1.
         */
        template<typename Run>
        [[nodiscard]] Measurement measure_rate(const Options& options,
                                               Bench::DeviceWarmer* warmer, Run run,
                                               double work_per_scale,
                                               std::uint64_t first_scale = 16)
        {
            Bench::warm_device(warmer);
            const std::uint64_t scale = Detail::scale_of(options, run, first_scale);
            const double work = work_per_scale * static_cast<double>(scale);
            Measurement best;
            bool best_is_warm = false;
            for (int i = 0; i < Detail::K_ATTEMPTS; ++i)
            {
                Measurement current = Detail::attempt(options, warmer, run, scale, work);
                if (current.runs == 0)
                    continue;
                const bool warm = warmer == nullptr || warmer->is_still_warm();
                const bool done = warm && current.within_limit;
                if (best.runs == 0 || (warm && !best_is_warm) ||
                    (warm == best_is_warm && current.spread < best.spread))
                {
                    best = std::move(current);
                    best_is_warm = warm;
                }
                if (done)
                    break;
            }
            return best;
        }
    } // namespace Ceilings
} // namespace SushiBLAS
