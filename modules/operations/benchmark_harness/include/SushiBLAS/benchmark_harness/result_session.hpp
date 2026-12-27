/**************************************************************************/
/* result_session.hpp                                                     */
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
 * @file result_session.hpp
 * @brief Declares ResultSession, which records a benchmark program into a result stream.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <cstdint>
#include <fstream>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/report/run_observer.hpp>

#include <SushiBLAS/core/version.hpp>
#include <SushiBLAS/benchmark_harness/build_configuration.hpp>
#include <SushiBLAS/benchmark_harness/device_identity.hpp>
#include <SushiBLAS/benchmark_harness/environment_value.hpp>
#include <SushiBLAS/benchmark_harness/kernel_variant_log.hpp>
#include <SushiBLAS/benchmark_harness/result_row.hpp>
#include <SushiBLAS/benchmark_harness/result_stream.hpp>
#include <SushiBLAS/benchmark_harness/run_work_recorder.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /**
         * @brief Writes every row of a program to a stream, with the work and the kernel variants
         *        the row ran.
         *
         * A program has one session at most; the timing loop, the tables and the guard ask
         * current() for it.
         * @see modules/operations/benchmark_harness/README.md
         */
        class ResultSession final
        {
            public:
                /**
                 * @brief Starts the program's session when SUSHI_BENCH_RESULTS names a file; a
                 *        second call returns the first session.
                 * @return The session, or null when the variable is unset or empty.
                 * @throws std::runtime_error when the file cannot be written.
                 */
                static ResultSession* start_from_environment(
                    std::string_view program, const EnvironmentLookup& lookup = process_environment)
                {
                    static std::ofstream file;
                    static std::unique_ptr<ResultSession> instance;
                    if (instance != nullptr)
                        return instance.get();
                    const std::string path = environment_value(K_RESULTS_VARIABLE, lookup);
                    if (path.empty())
                        return nullptr;
                    file.open(path, std::ios::binary | std::ios::trunc);
                    if (!file)
                        throw std::runtime_error("the result file cannot be written: " + path);
                    instance = std::make_unique<ResultSession>(file, program);
                    return instance.get();
                }

                /** @brief Returns the program's session, or null when none was started. */
                [[nodiscard]] static ResultSession* current() noexcept
                {
                    return current_;
                }

                /**
                 * @brief Opens a stream on @p out and becomes the program's session.
                 * @pre @p out outlives the session.
                 */
                ResultSession(std::ostream& out, std::string_view program)
                    : stream_(out, ProgramIdentity{std::string(program), "SushiBLAS",
                                                   SUSHIBLAS_VERSION_STRING,
                                                   build_configuration_name()}),
                      recorder_(std::make_shared<RunWorkRecorder>())
                {
                    current_ = this;
                }

                ResultSession(const ResultSession&) = delete;
                ResultSession& operator=(const ResultSession&) = delete;
                ResultSession(ResultSession&&) = delete;
                ResultSession& operator=(ResultSession&&) = delete;

                /** @brief Stops being the program's session. */
                ~ResultSession()
                {
                    KernelVariantLog::remove();
                    current_ = nullptr;
                }

                /** @brief Returns the stream, for the lines that belong to no row. */
                [[nodiscard]] ResultStream& stream() noexcept
                {
                    return stream_;
                }

                /**
                 * @brief Records the runs of @p runtime from here on, and writes the device once.
                 *
                 * Call it again after each Engine is built, since an Engine sets the variant
                 * observer of its own.
                 * @param section Written after the operation of every later row; empty for none.
                 */
                void observe(SushiRuntime::Runtime& runtime, const sycl::device& device,
                             std::string section)
                {
                    section_ = std::move(section);
                    KernelVariantLog::install();
                    if (handle_)
                        return;
                    handle_ = runtime.add_run_observer(recorder_);
                    stream_.device(
                        identify_device(device, environment_value(K_SELECTOR_VARIABLE)));
                }

                /** @brief Says that a row starts. */
                void begin(std::string_view operation, std::string_view dtype, std::int64_t size)
                {
                    stream_.begin(named(operation), dtype, size);
                }

                /**
                 * @brief Returns what one iteration ran since the last call, and starts again.
                 * @param iterations How many iterations ran since then; at least 1.
                 */
                [[nodiscard]] RowWork take_work(double iterations)
                {
                    RowWork work = recorder_->take(iterations);
                    work.variants = KernelVariantLog::take();
                    return work;
                }

                /** @brief Writes a timed row. */
                void row(ResultRow row)
                {
                    row.operation = named(row.operation);
                    stream_.row(row);
                }

                /** @brief Says that the device cannot run the rows of an operation, and why. */
                void skip(std::string_view operation, std::string_view dtype,
                          std::string_view reason)
                {
                    stream_.skip(named(operation), dtype, reason);
                }

            private:
                /** @brief Returns the operation's name with the section after it. */
                [[nodiscard]] std::string named(std::string_view operation) const
                {
                    std::string name(operation);
                    if (!section_.empty())
                        name += " " + section_;
                    return name;
                }

                /// @brief The program's session, or null.
                static inline ResultSession* current_ = nullptr;

                /// @brief Where the lines go.
                ResultStream stream_;

                /// @brief Sums what the runs of a row dispatched.
                std::shared_ptr<RunWorkRecorder> recorder_;

                /// @brief Takes the recorder out of its runtime.
                SushiRuntime::RunObserverHandle handle_;

                /// @brief Tells two sections of one program apart that time the same operations.
                std::string section_;
        };
    } // namespace Bench
} // namespace SushiBLAS
