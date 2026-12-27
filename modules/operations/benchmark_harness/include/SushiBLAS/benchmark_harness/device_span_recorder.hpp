/**************************************************************************/
/* device_span_recorder.hpp                                               */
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
 * @file device_span_recorder.hpp
 * @brief Declares DeviceSpanRecorder, the run observer that sums the device span of every run.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/report/node_event_record.hpp>
#include <SushiRuntime/report/run_observer.hpp>

#include <SushiBLAS/benchmark_harness/environment_value.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /** @brief Holds how many runs a recorder saw and the device time they spanned. */
        struct DeviceSpanTally
        {
            std::uint64_t runs = 0;        /**< Runs reported so far. */
            std::uint64_t nanoseconds = 0; /**< Sum of their device spans. */
        };

        namespace Detail
        {
            /** @brief Returns whether a record before @p at in @p events ran on its device. */
            [[nodiscard]] inline bool device_seen_before(
                const std::vector<SushiRuntime::NodeEventRecord>& events, std::size_t at) noexcept
            {
                for (std::size_t i = 0; i < at; ++i)
                {
                    if (events[i].device_index == events[at].device_index)
                        return true;
                }
                return false;
            }
        } // namespace Detail

        /**
         * @brief Returns the widest device span of one run in nanoseconds, each device's from
         *        its first record's start to its last record's end, host records left out.
         */
        [[nodiscard]] inline std::uint64_t run_device_nanoseconds(
            const SushiRuntime::RunObservation& run) noexcept
        {
            const std::vector<SushiRuntime::NodeEventRecord>& events = run.events;
            std::uint64_t widest = 0;
            for (std::size_t i = 0; i < events.size(); ++i)
            {
                const std::uint32_t device = events[i].device_index;
                if (device == SushiRuntime::K_HOST_DEVICE_INDEX ||
                    Detail::device_seen_before(events, i))
                    continue;
                std::uint64_t first = events[i].start_ns;
                std::uint64_t last = events[i].end_ns;
                for (std::size_t j = i + 1; j < events.size(); ++j)
                {
                    if (events[j].device_index != device)
                        continue;
                    first = events[j].start_ns < first ? events[j].start_ns : first;
                    last = events[j].end_ns > last ? events[j].end_ns : last;
                }
                const std::uint64_t span = last > first ? last - first : 0;
                widest = span > widest ? span : widest;
            }
            return widest;
        }

        /**
         * @brief Sums the device span of every run a runtime reports; the timing loop reads it
         *        around each timed iteration.
         * @see modules/operations/benchmark_harness/README.md
         */
        class DeviceSpanRecorder final : public SushiRuntime::RunObserver
        {
            public:
                /**
                 * @brief Adds the program's recorder to @p runtime when SB_BENCH_PROFILE names a
                 *        folder or SUSHI_BENCH_RESULTS a file; a second call returns the first
                 *        recorder.
                 * @return The recorder, or null when both variables are unset or empty.
                 */
                [[nodiscard]] static DeviceSpanRecorder* start_from_environment(
                    SushiRuntime::Runtime& runtime,
                    const EnvironmentLookup& lookup = process_environment)
                {
                    static std::shared_ptr<DeviceSpanRecorder> instance;
                    static SushiRuntime::RunObserverHandle handle;
                    if (instance != nullptr)
                        return instance.get();
                    if (environment_value(K_PROFILE_FOLDER_VARIABLE, lookup).empty() &&
                        environment_value(K_RESULTS_VARIABLE, lookup).empty())
                        return nullptr;
                    instance = std::make_shared<DeviceSpanRecorder>();
                    handle = runtime.add_run_observer(instance);
                    current_ = instance.get();
                    return current_;
                }

                /** @brief Returns the program's recorder, or null when none was started. */
                [[nodiscard]] static const DeviceSpanRecorder* current() noexcept
                {
                    return current_;
                }

                /** @brief Adds one run and its device span. */
                void on_run(const SushiRuntime::RunObservation& observation) noexcept override
                {
                    nanoseconds_.fetch_add(run_device_nanoseconds(observation),
                                           std::memory_order_relaxed);
                    runs_.fetch_add(1, std::memory_order_release);
                }

                /** @brief Returns the runs seen so far and their summed device span. */
                [[nodiscard]] DeviceSpanTally tally() const noexcept
                {
                    DeviceSpanTally seen;
                    seen.runs = runs_.load(std::memory_order_acquire);
                    seen.nanoseconds = nanoseconds_.load(std::memory_order_relaxed);
                    return seen;
                }

            private:
                /// @brief The recorder start_from_environment added, or null.
                static inline DeviceSpanRecorder* current_ = nullptr;

                /// @brief Runs reported so far.
                std::atomic<std::uint64_t> runs_{0};

                /// @brief Sum of their device spans.
                std::atomic<std::uint64_t> nanoseconds_{0};
        };
    } // namespace Bench
} // namespace SushiBLAS
