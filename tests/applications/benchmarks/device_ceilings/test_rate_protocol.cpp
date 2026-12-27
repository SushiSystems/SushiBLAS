/**************************************************************************/
/* test_rate_protocol.cpp                                                 */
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
 * @file test_rate_protocol.cpp
 * @brief Tests the scale, the rate and the retries of measure_rate on scripted times.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/benchmark_harness/device_warmer.hpp>

#include <ceilings_options.hpp>
#include <rate_protocol.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns two warm-up runs, three timed ones and a minimum of 1000 ns. */
            Ceilings::Options scripted_protocol()
            {
                Ceilings::Options options;
                options.warmup = 2;
                options.warmup_ms = 0.0;
                options.runs = 3;
                options.min_span_ms = 0.001;
                options.spread_limit = 0.1;
                return options;
            }
        } // namespace

        TEST(Small_RateProtocol, TheRateIsTheWorkOverTheMedianTime)
        {
            const auto ten_nanoseconds_a_step = [](std::uint64_t scale) { return scale * 10U; };

            const Ceilings::Measurement measured =
                Ceilings::measure_rate(scripted_protocol(), nullptr, ten_nanoseconds_a_step,
                                       5.0);

            EXPECT_DOUBLE_EQ(measured.rate, 5.0 / 10.0e-9);
        }

        TEST(Small_RateProtocol, TheScaleGrowsUntilARunLastsTheMinimum)
        {
            std::uint64_t last = 0;

            static_cast<void>(Ceilings::measure_rate(scripted_protocol(), nullptr,
                                                     [&](std::uint64_t scale)
            {
                last = scale;
                return scale;
            }, 1.0, 1U));

            EXPECT_GE(last, std::uint64_t{1000});
        }

        TEST(Small_RateProtocol, ASteadyMeasurementIsTakenOnce)
        {
            int calls = 0;

            static_cast<void>(Ceilings::measure_rate(scripted_protocol(), nullptr,
                                                     [&](std::uint64_t)
            {
                ++calls;
                return std::uint64_t{5000};
            }, 1.0));

            // One run finds the scale, two warm up and three are timed.
            EXPECT_EQ(calls, 6);
        }

        TEST(Small_RateProtocol, TheDeviceIsWarmedBeforeTheScaleAndAroundAnAttempt)
        {
            int bursts = 0;
            Bench::DeviceWarmer warmer(
                [&]
                {
                    ++bursts;
                    return 1.0;
                },
                [] { return 0.0; }, Bench::WarmthPolicy{0.0, 0.0, 0.9});

            static_cast<void>(Ceilings::measure_rate(
                scripted_protocol(), &warmer, [](std::uint64_t) { return std::uint64_t{5000}; },
                1.0));

            EXPECT_EQ(bursts, 3);
        }

        TEST(Small_RateProtocol, AnAttemptTheDeviceSlowedDownInIsTakenAgain)
        {
            // Settling, before and after the first attempt, before and after the second one.
            const std::vector<double> bursts{1.0, 1.0, 2.0, 1.0, 1.0};
            std::size_t burst = 0;
            Bench::DeviceWarmer warmer([&] { return bursts.at(burst++); }, [] { return 0.0; },
                                       Bench::WarmthPolicy{0.0, 0.0, 0.9});

            const Ceilings::Measurement measured = Ceilings::measure_rate(
                scripted_protocol(), &warmer,
                [&](std::uint64_t) { return std::uint64_t{burst < 3U ? 8000U : 4000U}; }, 1.0,
                1U);

            EXPECT_DOUBLE_EQ(measured.rate, 1.0 / 4000.0e-9);
        }

        TEST(Small_RateProtocol, TheSteadiestOfThreeUnsteadyAttemptsIsKept)
        {
            const std::vector<std::uint64_t> times{5000,                         // the scale
                                                   5000, 5000, 5000, 9000, 5000, // spread 0.8
                                                   5000, 5000, 5000, 6000, 5000, // spread 0.2
                                                   5000, 5000, 5000, 7000, 5000};
            std::size_t calls = 0;

            const Ceilings::Measurement measured = Ceilings::measure_rate(
                scripted_protocol(), nullptr,
                [&](std::uint64_t) { return times.at(calls++); }, 1.0);

            EXPECT_DOUBLE_EQ(measured.spread, 0.2);
            EXPECT_FALSE(measured.within_limit);
        }

        TEST(Small_RateProtocol, EveryTimedRunLeavesItsRate)
        {
            const Ceilings::Measurement measured = Ceilings::measure_rate(
                scripted_protocol(), nullptr,
                [](std::uint64_t) { return std::uint64_t{5000}; }, 1.0, 1U);

            EXPECT_EQ(measured.samples.size(), std::size_t{3});
        }

        TEST(Small_RateProtocol, ARunThatTakesNoTimeGivesNoMeasurement)
        {
            const Ceilings::Measurement measured = Ceilings::measure_rate(
                scripted_protocol(), nullptr, [](std::uint64_t) { return std::uint64_t{0}; }, 1.0);

            EXPECT_EQ(measured.runs, 0U);
        }
    } // namespace Test
} // namespace SushiBLAS
