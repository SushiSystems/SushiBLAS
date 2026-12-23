/**************************************************************************/
/* test_device_span_recorder.cpp                                          */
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
 * @file test_device_span_recorder.cpp
 * @brief Tests run_device_nanoseconds and DeviceSpanRecorder over runs written by hand.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiRuntime/report/node_event_record.hpp>
#include <SushiRuntime/report/run_observer.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/benchmark_harness/device_span_recorder.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a record of one dispatch on @p device from @p start to @p end. */
            SushiRuntime::NodeEventRecord dispatch(std::uint32_t device, std::uint64_t start,
                                                   std::uint64_t end)
            {
                SushiRuntime::NodeEventRecord record;
                record.device_index = device;
                record.start_ns = start;
                record.end_ns = end;
                return record;
            }

            /** @brief A lookup that finds no variable. */
            std::optional<std::string> nothing_is_set(const char*)
            {
                return std::nullopt;
            }

            /** @brief Returns a run of the given dispatches. */
            SushiRuntime::RunObservation run_of(std::vector<SushiRuntime::NodeEventRecord> events)
            {
                SushiRuntime::RunObservation run;
                run.events = std::move(events);
                return run;
            }
        } // namespace

        TEST(Small_DeviceSpanRecorder, ARunSpansItsFirstStartToItsLastEnd)
        {
            const SushiRuntime::RunObservation run = run_of({dispatch(0, 100, 300),
                                                             dispatch(0, 250, 1100)});

            EXPECT_EQ(Bench::run_device_nanoseconds(run), std::uint64_t{1000});
        }

        TEST(Small_DeviceSpanRecorder, ARunLeavesItsHostRecordsOut)
        {
            const SushiRuntime::RunObservation run = run_of(
                {dispatch(0, 100, 200), dispatch(SushiRuntime::K_HOST_DEVICE_INDEX, 0, 5000)});

            EXPECT_EQ(Bench::run_device_nanoseconds(run), std::uint64_t{100});
        }

        TEST(Small_DeviceSpanRecorder, ARunOnTwoDevicesTakesTheWiderSpan)
        {
            const SushiRuntime::RunObservation run = run_of({dispatch(0, 100, 200),
                                                             dispatch(1, 1000, 1500)});

            EXPECT_EQ(Bench::run_device_nanoseconds(run), std::uint64_t{500});
        }

        TEST(Small_DeviceSpanRecorder, ARecorderCountsTheRunsItSees)
        {
            Bench::DeviceSpanRecorder recorder;

            recorder.on_run(run_of({dispatch(0, 100, 1100)}));
            recorder.on_run(run_of({dispatch(0, 0, 500)}));

            EXPECT_EQ(recorder.tally().runs, std::uint64_t{2});
        }

        TEST(Small_DeviceSpanRecorder, ARecorderSumsTheSpansOfItsRuns)
        {
            Bench::DeviceSpanRecorder recorder;

            recorder.on_run(run_of({dispatch(0, 100, 1100)}));
            recorder.on_run(run_of({dispatch(0, 0, 500)}));

            EXPECT_EQ(recorder.tally().nanoseconds, std::uint64_t{1500});
        }

        TEST(Medium_DeviceSpanRecorder, WithoutTheFolderVariableNoRecorderStarts)
        {
            const Bench::DeviceSpanRecorder* recorder =
                Bench::DeviceSpanRecorder::start_from_environment(TestEnvironment::runtime(),
                                                                  nothing_is_set);

            EXPECT_EQ(recorder, nullptr);
        }
    } // namespace Test
} // namespace SushiBLAS
