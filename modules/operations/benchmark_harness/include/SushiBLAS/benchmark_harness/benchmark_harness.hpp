/**************************************************************************/
/* benchmark_harness.hpp                                                  */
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
 * @file benchmark_harness.hpp
 * @brief Declares the argument, environment, fill, timing and table helpers the benchmarks share.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <initializer_list>
#include <optional>
#include <iostream>
#include <ostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include <algorithm>

#include <SushiRuntime/api/data/residency.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/profile/profile.hpp>
#include <SushiBLAS/benchmark_harness/build_configuration.hpp>
#include <SushiBLAS/benchmark_harness/device_span_recorder.hpp>
#include <SushiBLAS/benchmark_harness/device_warmer.hpp>
#include <SushiBLAS/benchmark_harness/device_warmth.hpp>
#include <SushiBLAS/benchmark_harness/iteration_budget.hpp>
#include <SushiBLAS/benchmark_harness/result_row.hpp>
#include <SushiBLAS/benchmark_harness/result_session.hpp>
#include <SushiBLAS/benchmark_harness/row_filter.hpp>
#if SB_ENABLE_PROFILER
#include <SushiBLAS/benchmark_harness/profile_session.hpp>
#endif
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>

/// @brief Holds the helpers shared by the benchmark programs.
namespace SushiBLAS::Bench
{
    /// @brief Bytes in one gigabyte, as used for GB/s.
    constexpr double K_BYTES_PER_GIGABYTE = 1.0e9;

    /// @brief Floating-point operations in one GFLOP, as used for GFLOP/s.
    constexpr double K_FLOPS_PER_GIGAFLOP = 1.0e9;

    /**
     * @brief Returns the sizes given on the command line, or the defaults when none are given.
     * @throws std::invalid_argument when an argument is not a positive integer.
     */
    [[nodiscard]] inline std::vector<int64_t> parse_sizes(int argc, char** argv,
                                                          const std::vector<int64_t>& defaults)
    {
        if (argc <= 1)
            return defaults;

        std::vector<int64_t> sizes;
        sizes.reserve(static_cast<std::size_t>(argc - 1));
        for (int i = 1; i < argc; ++i)
        {
            char* end = nullptr;
            const long long value = std::strtoll(argv[i], &end, 10);
            if (end == argv[i] || *end != '\0' || value <= 0)
                throw std::invalid_argument(std::string("size is not a positive integer: ") +
                                            argv[i]);
            sizes.push_back(static_cast<int64_t>(value));
        }
        return sizes;
    }

    /// @brief Returns the name of an engine execution mode.
    [[nodiscard]] inline const char* execution_mode_name(ExecutionMode mode) noexcept
    {
        switch (mode)
        {
            case ExecutionMode::Auto:
                return "Auto";
            case ExecutionMode::ForceSYCL:
                return "ForceSYCL";
            case ExecutionMode::ForceReference:
                return "ForceReference";
        }
        return "UNKNOWN";
    }

    /// @brief Returns the name of a storage layout.
    [[nodiscard]] inline const char* layout_name(Core::Layout layout) noexcept
    {
        switch (layout)
        {
            case Core::Layout::RowMajor:
                return "RowMajor";
            case Core::Layout::ColumnMajor:
                return "ColumnMajor";
        }
        return "UNKNOWN";
    }

    /**
     * @brief Allocates a dense device-resident benchmark tensor on @p engine.
     * @param dims Shape of the tensor.
     * @param dtype Element type; Float32 by default.
     */
    [[nodiscard]] inline Tensor create_tensor(Engine& engine,
                                              std::initializer_list<int64_t> dims,
                                              Core::DataType dtype = Core::DataType::Float32)
    {
        return engine.create_tensor(dims, dtype, SushiRuntime::Residency::Device);
    }

    /**
     * @brief Allocates a host-accessible benchmark tensor on @p engine for host-written inputs.
     * @param dims Shape of the tensor.
     * @param dtype Element type.
     */
    [[nodiscard]] inline Tensor create_host_tensor(Engine& engine,
                                                   std::initializer_list<int64_t> dims,
                                                   Core::DataType dtype)
    {
        return engine.create_tensor(dims, dtype, SushiRuntime::Residency::Host);
    }

    /**
     * @brief Prints the device a probe tensor lives on, the build, the mode a RecordingGraph
     *        records under unless a benchmark sets another, and the layout.
     */
    inline void print_environment(Engine& engine)
    {
        const Tensor probe = create_tensor(engine, {1});
        const std::string device = probe.device().get_info<sycl::info::device::name>();
        std::printf("device:        %s\n", device.c_str());
        std::printf("build:         %s\n", build_configuration_name());
        const Device::Profile& profile = Device::profile_for(probe.device());
        std::printf("compute units: %zu\n", profile.compute_units);
        std::printf("cache bytes:   %zu\n", profile.cache_bytes);
        std::printf("blocking:      inner %zu, outer %zu, stream %zu, min operand %zu\n",
                    profile.blocking.inner_bytes, profile.blocking.outer_bytes,
                    profile.blocking.stream_bytes, profile.blocking.min_operand_bytes);
        std::printf("record mode:   %s\n", execution_mode_name(K_DEFAULT_RECORDING_MODE));
        std::printf("layout:        %s\n", layout_name(engine.layout()));
        const IterationBudget budget;
        std::printf("iterations:    %d warm-up, %d to %d timed in %g s\n\n", budget.warmups,
                    budget.fewest_timed, budget.most_timed, budget.timed_seconds);
    }

    /**
     * @brief Prints the environment, then starts the SushiProfiler record of SB_BENCH_PROFILE and
     *        the result file of SUSHI_BENCH_RESULTS, both with the device span recorder.
     * @param scenario The program's name; the record is `<scenario>.sprec.json` in that folder.
     * @return What keeps the device at full speed; it warms nothing under a profile session. Keep
     *         it as long as rows are timed, and not longer than @p engine.
     */
    [[nodiscard]] inline DeviceWarmth start_benchmark(SushiRuntime::Runtime& runtime,
                                                      Engine& engine, const char* scenario)
    {
        print_environment(engine);
#if SB_ENABLE_PROFILER
        if (ProfileSession::start_from_environment(runtime, scenario) != nullptr)
            std::printf("profile:       recording to %s, %d warm-up iterations a row\n",
                        environment_value(K_PROFILE_FOLDER_VARIABLE).c_str(),
                        IterationBudget{}.warmups);
#else
        static_cast<void>(scenario);
#endif
        if (DeviceSpanRecorder::start_from_environment(runtime) != nullptr)
            std::printf("device ms:     the median device span of a row's timed iterations\n\n");
        if (ResultSession* results = ResultSession::start_from_environment(scenario))
            results->observe(runtime, create_tensor(engine, {1}).device(),
                             engine.layout() == Core::Layout::ColumnMajor
                                 ? layout_name(engine.layout())
                                 : "");
#if SB_ENABLE_PROFILER
        if (ProfileSession::current() != nullptr)
            return DeviceWarmth();
#endif
        return DeviceWarmth(runtime, engine, [](const ProductRate& best)
        {
            if (ResultSession* results = ResultSession::current())
                results->stream().property({"product_rate", "FLOP/s", best.operations_per_second,
                                            "FLOAT32", static_cast<std::uint64_t>(best.order), {}});
        });
    }

    /**
     * @brief Returns the name of a benchmarked data type.
     * @throws std::invalid_argument for a dtype that is not real or complex floating point.
     */
    [[nodiscard]] inline const char* dtype_name(Core::DataType dtype)
    {
        switch (dtype)
        {
            case Core::DataType::Half:
                return "HALF";
            case Core::DataType::Float32:
                return "FLOAT32";
            case Core::DataType::Float64:
                return "FLOAT64";
            case Core::DataType::Complex32:
                return "COMPLEX32";
            case Core::DataType::Complex64:
                return "COMPLEX64";
            default:
                throw std::invalid_argument(
                    "benchmark dtype is not HALF, FLOAT32, FLOAT64, COMPLEX32 or COMPLEX64");
        }
    }

    /**
     * @brief Returns the bytes one element of a benchmarked data type occupies.
     * @throws std::invalid_argument for a dtype that is not real or complex floating point.
     */
    [[nodiscard]] inline std::size_t dtype_bytes(Core::DataType dtype)
    {
        switch (dtype)
        {
            case Core::DataType::Half:
                return sizeof(sycl::half);
            case Core::DataType::Float32:
                return sizeof(float);
            case Core::DataType::Float64:
                return sizeof(double);
            case Core::DataType::Complex32:
                return sizeof(std::complex<float>);
            case Core::DataType::Complex64:
                return sizeof(std::complex<double>);
            default:
                throw std::invalid_argument(
                    "benchmark dtype is not HALF, FLOAT32, FLOAT64, COMPLEX32 or COMPLEX64");
        }
    }

    /// @brief Returns whether the engine's device holds the aspect a dtype's record check asks.
    [[nodiscard]] inline bool device_supports(Engine& engine, Core::DataType dtype)
    {
        const Tensor probe = create_tensor(engine, {1});
        const Device::Profile& profile = Device::profile_for(probe.device());
        if (dtype == Core::DataType::Half)
            return profile.supports_fp16;
        if (dtype == Core::DataType::Float64 || dtype == Core::DataType::Complex64)
            return profile.supports_fp64;
        return true;
    }

    /**
     * @brief Prints a "skipped" row and writes it to the program's result session, if it has one.
     * @param op The routine or section the row stands for.
     * @param reason Why the device cannot run it.
     */
    inline void skip_rows(const char* op, Core::DataType dtype, const char* reason)
    {
        std::printf("%-10s %-8s skipped: %s\n", op, dtype_name(dtype), reason);
        if (ResultSession* const results = ResultSession::current())
            results->skip(op, dtype_name(dtype), reason);
    }

    /**
     * @brief Prints a "skipped" row for a dtype the engine's device cannot compute.
     * @param op The routine or section the row stands for.
     * @return Whether the device lacks the dtype's aspect, so the caller skips it.
     */
    [[nodiscard]] inline bool skip_unsupported(Engine& engine, Core::DataType dtype, const char* op)
    {
        if (device_supports(engine, dtype))
            return false;
        skip_rows(op, dtype, "the device lacks the dtype's aspect");
        return true;
    }

    /**
     * @brief Writes one value into every element of a HALF, FLOAT32, FLOAT64, COMPLEX32 or
     *        COMPLEX64 tensor; a complex element gets the value as its real part and zero as its
     *        imaginary part.
     * @throws std::invalid_argument for any other dtype.
     */
    inline void fill_tensor(Tensor& tensor, double value)
    {
        const std::size_t count = static_cast<std::size_t>(tensor.num_elements);
        switch (tensor.dtype)
        {
            case Core::DataType::Half:
                SushiBLAS::IO().from_vector(
                    tensor, std::vector<sycl::half>(count, static_cast<sycl::half>(value)));
                return;
            case Core::DataType::Float32:
                SushiBLAS::IO().from_vector(tensor,
                                        std::vector<float>(count, static_cast<float>(value)));
                return;
            case Core::DataType::Float64:
                SushiBLAS::IO().from_vector(tensor, std::vector<double>(count, value));
                return;
            case Core::DataType::Complex32:
                SushiBLAS::IO().from_vector(
                    tensor, std::vector<std::complex<float>>(
                                count, std::complex<float>(static_cast<float>(value), 0.0F)));
                return;
            case Core::DataType::Complex64:
                SushiBLAS::IO().from_vector(
                    tensor, std::vector<std::complex<double>>(count,
                                                              std::complex<double>(value, 0.0)));
                return;
            default:
                throw std::invalid_argument(
                    "benchmark dtype is not HALF, FLOAT32, FLOAT64, COMPLEX32 or COMPLEX64");
        }
    }

    namespace Detail
    {
        /** @brief Opens the next period of the program's profile session; does nothing without one. */
        inline void mark_iteration()
        {
#if SB_ENABLE_PROFILER
            ProfileSession::mark_current_iteration();
#endif
        }
    } // namespace Detail

    /// @brief Holds a set of timed iterations in seconds: its median, its minimum and its samples.
    struct Timing
    {
        double median_seconds; /**< Median wall time of one iteration. */
        double min_seconds;    /**< Shortest wall time of one iteration. */
        /// @brief Median device span; empty unless each timed iteration reported a run.
        std::optional<double> device_median_seconds = std::nullopt;

        std::vector<double> samples = {};        /**< Wall time of each iteration, in order. */
        std::vector<double> device_samples = {}; /**< Device span of each; empty without spans. */
        RowWork ran = {}; /**< What an iteration ran; empty while no result session runs. */
        bool full_speed = true; /**< Whether the device kept its best speed, as far as known. */
    };

    namespace Detail
    {
        /** @brief Returns the median of @p values; the mean of the middle pair when even. */
        [[nodiscard]] inline double median_of(std::vector<double> values)
        {
            std::sort(values.begin(), values.end());
            const std::size_t middle = values.size() / 2;
            return values.size() % 2 == 0 ? 0.5 * (values[middle - 1] + values[middle])
                                           : values[middle];
        }
    } // namespace Detail

    namespace Detail
    {
        /** @brief Runs the warm-up iterations of a body and times each of the timed ones. */
        template<typename Body, typename Now>
        [[nodiscard]] Timing time_once(Body& body, Now& now, const DeviceSpanRecorder* recorder,
                                       const IterationBudget& budget)
        {
            ResultSession* const results = ResultSession::current();
            for (int i = 0; i < budget.warmups; ++i)
            {
                Detail::mark_iteration();
                SB_ZONE("bench.iteration");
                body();
            }
            if (results != nullptr)
                static_cast<void>(results->take_work(1.0));

            constexpr double K_SECONDS_PER_NANOSECOND = 1.0e-9;
            std::vector<double> seconds;
            std::vector<double> device_seconds;
            seconds.reserve(static_cast<std::size_t>(budget.most_timed));
            device_seconds.reserve(static_cast<std::size_t>(budget.most_timed));
            double spent = 0.0;
            while (budget.times_on(static_cast<int>(seconds.size()), spent))
            {
                Detail::mark_iteration();
                SB_ZONE("bench.iteration");
                const DeviceSpanTally before =
                    recorder != nullptr ? recorder->tally() : DeviceSpanTally{};
                const double start = now();
                body();
                const double stop = now();
                seconds.push_back(stop - start);
                spent += seconds.back();
                const DeviceSpanTally after =
                    recorder != nullptr ? recorder->tally() : DeviceSpanTally{};
                const double spanned = static_cast<double>(after.nanoseconds - before.nanoseconds);
                if (after.runs > before.runs)
                    device_seconds.push_back(spanned * K_SECONDS_PER_NANOSECOND);
            }

            const double fastest = *std::min_element(seconds.begin(), seconds.end());
            Timing timing{Detail::median_of(seconds), fastest};
            if (device_seconds.size() == seconds.size())
            {
                timing.device_median_seconds = Detail::median_of(device_seconds);
                timing.device_samples = std::move(device_seconds);
            }
            timing.samples = std::move(seconds);
            if (results != nullptr)
                timing.ran = results->take_work(static_cast<int>(timing.samples.size()));
            return timing;
        }
    } // namespace Detail

    /**
     * @brief Brings the device to full speed, runs warm-up iterations of a body, then times each
     *        of the timed iterations; once more when the device slowed down meanwhile.
     * @tparam Body Callable that runs one whole iteration and returns when its work is done.
     * @param now Returns the current time in seconds.
     * @param recorder Read before and after each timed iteration; the program's by default.
     * @param warmer Works the device first; the program's by default, null for no work.
     */
    template<typename Body, typename Now = SteadyClock>
    [[nodiscard]] Timing time_iterations(Body body, Now now = Now{},
                                         const DeviceSpanRecorder* recorder =
                                             DeviceSpanRecorder::current(),
                                         const IterationBudget& budget = IterationBudget{},
                                         DeviceWarmer* warmer = DeviceWarmth::current())
    {
        constexpr int K_MOST_TRIES = 2;
        for (int tried = 1;; ++tried)
        {
            const bool warm = warm_device(warmer);
            Timing timing = Detail::time_once(body, now, recorder, budget);
            timing.full_speed = warm && (warmer == nullptr || warmer->is_still_warm());
            if (timing.full_speed || !warm || tried == K_MOST_TRIES)
                return timing;
        }
    }

    /**
     * @brief Names the graph a benchmark program owns after the scenario it measures.
     *
     * The runtime writes the name into the spans of the graph's runs, so a profile of several
     * scenarios separates them.
     * @param scenario The name of the scenario, such as "gemm".
     */
    inline void label_graph(RecordingGraph& graph, const char* scenario)
    {
        graph.set_label(scenario);
    }

    /**
     * @brief Times recording one operation on a graph the benchmark owns and running that graph.
     *
     * Each iteration records on a graph that is empty, runs it and leaves it empty, so the
     * recording, the plan build and the run are all inside the timing.
     * @tparam Record Callable that records one operation through graph.recorder().
     * @throws std::runtime_error when a run fails or the recording is refused.
     */
    template<typename Record>
    [[nodiscard]] Timing measure(RecordingGraph& graph, Record record,
                                 const IterationBudget& budget = IterationBudget{})
    {
        return time_iterations([&]()
        {
            record();
            graph.run().value();
        }, SteadyClock{}, DeviceSpanRecorder::current(), budget);
    }
    /**
     * @brief Writes one timed row to the program's result session; does nothing without one.
     * @param work Work one iteration does, in the unit work_per_unit names.
     * @param rate_unit The unit of the row's rate, such as "GB/s".
     */
    inline void record_row(const char* op, Core::DataType dtype, int64_t size, const Timing& timing,
                           double work, double work_per_unit, const char* rate_unit)
    {
        ResultSession* const results = ResultSession::current();
        if (results == nullptr)
            return;
        ResultRow row;
        row.operation = op;
        row.dtype = dtype_name(dtype);
        row.size = size;
        row.wall_seconds = timing.samples.empty() ? std::vector<double>{timing.median_seconds}
                                                  : timing.samples;
        row.device_seconds = timing.device_samples;
        row.work = work;
        row.rate_unit = rate_unit;
        row.rate_scale = work_per_unit;
        row.ran = timing.ran;
        row.full_speed = timing.full_speed;
        results->row(std::move(row));
    }

    /// @brief Names whether a result table prints the device ms column.
    enum class DeviceColumn : std::uint8_t
    {
        Hidden, /**< Rows print wall time only. */
        Shown   /**< Rows print the median device span after the minimum. */
    };

    /// @brief Prints benchmark results as a fixed-width table with one rate column.
    class ResultTable final
    {
        public:
            /**
             * @brief Prints the header row naming the rate unit, such as "GB/s".
             * @param out The stream the rows are written to; standard output by default.
             */
            explicit ResultTable(const char* rate_unit, std::ostream& out = std::cout)
                : ResultTable(rate_unit, RowFilter(), out)
            {

            }

            /**
             * @brief Prints the header row and keeps the filter its callers ask before timing; the
             *        device ms column shows while the program's recorder runs.
             * @param out The stream the rows are written to; standard output by default.
             */
            ResultTable(const char* rate_unit, RowFilter filter, std::ostream& out = std::cout)
                : ResultTable(rate_unit, std::move(filter),
                              DeviceSpanRecorder::current() != nullptr ? DeviceColumn::Shown
                                                                       : DeviceColumn::Hidden,
                              out)
            {

            }

            /** @brief Prints the header row, with the device ms column when @p device is Shown. */
            ResultTable(const char* rate_unit, RowFilter filter, DeviceColumn device,
                        std::ostream& out)
                : out_(out), rate_unit_(rate_unit), filter_(std::move(filter)), device_(device)
            {
                char line[K_LINE_CAPACITY];
                if (device_ == DeviceColumn::Shown)
                    std::snprintf(line, sizeof(line), "%-10s %-8s %12s %12s %12s %12s %10s\n", "op",
                                  "dtype", "size", "median ms", "min ms", "device ms", rate_unit);
                else
                    std::snprintf(line, sizeof(line), "%-10s %-8s %12s %12s %12s %10s\n", "op",
                                  "dtype", "size", "median ms", "min ms", rate_unit);
                out_ << line;
            }

            /** @brief Tells whether the row of a label is asked for; ask before timing it. */
            [[nodiscard]] bool wants(std::string_view label) const noexcept
            {
                return filter_.wants(label);
            }

            /**
             * @brief Prints one row and records it; the rate is computed from the median time, and
             *        a shown device column prints `-` for a timing with no device span.
             */
            void print_row(const char* op, Core::DataType dtype, int64_t size,
                           const Timing& timing, double work_per_iteration,
                           double work_per_unit) const
            {
                constexpr double K_MILLISECONDS_PER_SECOND = 1.0e3;
                const double rate = work_per_iteration / work_per_unit / timing.median_seconds;
                char device[K_LINE_CAPACITY] = "";
                if (device_ == DeviceColumn::Shown && timing.device_median_seconds)
                    std::snprintf(device, sizeof(device), " %12.3f",
                                  *timing.device_median_seconds * K_MILLISECONDS_PER_SECOND);
                else if (device_ == DeviceColumn::Shown)
                    std::snprintf(device, sizeof(device), " %12s", "-");
                char line[K_LINE_CAPACITY];
                std::snprintf(line, sizeof(line), "%-10s %-8s %12lld %12.3f %12.3f%s %10.2f\n", op,
                              dtype_name(dtype), static_cast<long long>(size),
                              timing.median_seconds * K_MILLISECONDS_PER_SECOND,
                              timing.min_seconds * K_MILLISECONDS_PER_SECOND, device, rate);
                out_ << line;
                record_row(op, dtype, size, timing, work_per_iteration, work_per_unit,
                           rate_unit_.c_str());
            }

        private:
            /// @brief Bytes one printed line may take, its newline included.
            static constexpr std::size_t K_LINE_CAPACITY = 256;

            /// @brief The stream the rows go to.
            std::ostream& out_;

            /// @brief The unit of the rate column.
            std::string rate_unit_;

            /// @brief The rows the command line asks for.
            RowFilter filter_;

            /// @brief Whether rows print the device ms column.
            DeviceColumn device_ = DeviceColumn::Hidden;
    };

    /**
     * @brief Owns the graph one benchmark section records on and prints each timed operation as a
     *        row of a table.
     *
     * A section builds one RowTimer, creates its tensors, and calls time() once per routine; each
     * call is `measure` over the recorded operation and one `ResultTable::print_row`.
     */
    class RowTimer final
    {
        public:
            /**
             * @brief Builds a graph on the engine's scratch pool and mode, named after the scenario.
             * @param runtime The runtime the graph runs on; it outlives the timer.
             * @param engine The engine whose scratch pool and mode the graph takes.
             * @param scenario The name of the program, such as "signal".
             * @param table The table the rows are printed to; it outlives the timer.
             */
            RowTimer(SushiRuntime::Runtime& runtime, Engine& engine, const char* scenario,
                     const ResultTable& table)
                : graph_(runtime, engine.scratch_pool(), engine.mode()), table_(table)
            {
                label_graph(graph_, scenario);
            }

            /// @brief Returns the recorder the operation views of this section record through.
            [[nodiscard]] TaskRecorder& recorder() noexcept
            {
                return graph_.recorder();
            }

            /**
             * @brief Runs what record recorded once, untimed, so a timed operation can read it.
             * @tparam Record Callable that records operations through recorder().
             * @throws std::runtime_error when the run fails or the recording is refused.
             */
            template<typename Record>
            void prepare(Record record)
            {
                record();
                graph_.run().value();
            }

            /**
             * @brief Times one recorded operation and prints its row.
             * @tparam Record Callable that records one operation through recorder().
             * @param op The routine's name.
             * @param size The size column: an element count, an order or a depth.
             * @param work Work one iteration does, in the unit work_per_unit names.
             * @param work_per_unit Work per printed rate unit, such as K_BYTES_PER_GIGABYTE.
             */
            template<typename Record>
            void time(const char* op, Core::DataType dtype, int64_t size, double work,
                      double work_per_unit, Record record)
            {
                if (ResultSession* results = ResultSession::current())
                    results->begin(op, dtype_name(dtype), size);
                table_.print_row(op, dtype, size, measure(graph_, record), work, work_per_unit);
            }

        private:
            /// @brief The graph every operation of the section records on.
            RecordingGraph graph_;

            /// @brief The table the rows go to.
            const ResultTable& table_;
    };

    /// @brief The error sink the guard reports to by default: one line on standard error.
    struct StderrSink
    {
        /// @brief Writes "benchmark failed: <message>" to standard error.
        void operator()(const char* message) const
        {
            std::fprintf(stderr, "benchmark failed: %s\n", message);
        }
    };

    /**
     * @brief Runs a benchmark body, turns any exception into a message and exit code 1, and ends
     *        the program's result stream.
     * @tparam Body Callable taking (int argc, char** argv) and returning nothing.
     * @tparam Sink Callable taking the exception's message as a `const char*`.
     * @param report Receives the message of a thrown exception; standard error by default.
     */
    template<typename Body, typename Sink = StderrSink>
    [[nodiscard]] int run_guarded(Body body, int argc, char** argv, Sink report = Sink{})
    {
        try
        {
            body(argc, argv);
            if (ResultSession* results = ResultSession::current())
                results->stream().end();
            return EXIT_SUCCESS;
        }
        catch (const std::exception& error)
        {
            report(error.what());
            if (ResultSession* results = ResultSession::current())
            {
                results->stream().error(error.what());
                results->stream().end();
            }
            return EXIT_FAILURE;
        }
    }
} // namespace SushiBLAS::Bench
