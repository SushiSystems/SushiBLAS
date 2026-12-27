/**************************************************************************/
/* test_benchmark_harness.cpp                                             */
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
 * @file test_benchmark_harness.cpp
 * @brief Tests the size parsing, the dtype names, the timing, measure and the guard the benchmarks share.
 * @author Mustafa Garip
 */

#include <atomic>
#include <complex>
#include <cstdint>
#include <cstdlib>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>

#include <SushiRuntime/report/node_event_record.hpp>
#include <SushiRuntime/report/run_observer.hpp>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/device_span_recorder.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Counts the calls it receives. */
        struct CallCounter
        {
            int* calls; /**< Receives one per call. */

            /** @brief Adds one to the count. */
            void operator()() const
            {
                ++*calls;
            }
        };

        /** @brief Shows the time a scripted body moved on. */
        struct ScriptedClock
        {
            const double* time; /**< The time in seconds. */

            /** @brief Returns the time. */
            double operator()() const
            {
                return *time;
            }
        };

        /** @brief Takes the next scripted duration on a scripted clock each call. */
        struct ScriptedBody
        {
            const std::vector<double>* durations; /**< What each call takes, in seconds. */
            double* time;                         /**< The clock the calls move on. */
            int* calls;                           /**< Counts the calls made so far. */

            /** @brief Moves the clock on by the call's duration. */
            void operator()() const
            {
                *time += durations->at(static_cast<std::size_t>((*calls)++));
            }
        };

        /** @brief Two warm-ups, then ten timed iterations whatever they take. */
        constexpr Bench::IterationBudget K_COUNTED{2, 10, 10, 0.0};

        /** @brief Two warm-ups of 90 s, then ten durations whose sorted middle pair is 5 and 6 s. */
        const std::vector<double> K_SCRAMBLED_DURATIONS{90.0, 90.0, 10.0, 1.0, 9.0, 2.0,
                                                        8.0,  3.0,  7.0,  4.0, 6.0, 5.0};

        /** @brief Times the scrambled durations on the scripted clock and returns the timing. */
        Bench::Timing time_on_the_scripted_clock(int* calls)
        {
            double time = 0.0;
            return Bench::time_iterations(ScriptedBody{&K_SCRAMBLED_DURATIONS, &time, calls},
                                          ScriptedClock{&time}, nullptr, K_COUNTED);
        }

        /** @brief Times a body around a warmer whose bursts take @p bursts seconds, in turn. */
        Bench::Timing time_between_bursts(const std::vector<double>& bursts, int* calls)
        {
            std::size_t burst = 0;
            const double time = 0.0;
            Bench::DeviceWarmer warmer([&] { return bursts.at(burst++); }, [] { return 0.0; },
                                       Bench::WarmthPolicy{0.0, 0.0, 0.9});
            return Bench::time_iterations(CallCounter{calls}, ScriptedClock{&time}, nullptr,
                                          K_COUNTED, &warmer);
        }

        /** @brief Reports one run of the next span to a recorder each call. */
        struct ReportingBody
        {
            Bench::DeviceSpanRecorder* recorder;     /**< Receives the runs. */
            const std::vector<std::uint64_t>* spans; /**< Each call's run span, in nanoseconds. */
            std::size_t* calls;                      /**< Counts the calls made so far. */

            /** @brief Reports a run on device 0 that spans the next span. */
            void operator()() const
            {
                SushiRuntime::NodeEventRecord record;
                record.device_index = 0;
                record.end_ns = (*spans)[(*calls)++];
                SushiRuntime::RunObservation run;
                run.events.push_back(record);
                recorder->on_run(run);
            }
        };

        /** @brief Two warm-up spans, then ten timed ones; the sorted middle pair is 5000 and 6000 ns. */
        const std::vector<std::uint64_t> K_REPORTED_SPANS{90000, 90000, 9000, 1000, 8000, 2000,
                                                          7000,  3000,  6000, 4000, 5000, 10000};

        /** @brief Times a body that reports K_REPORTED_SPANS to a recorder. */
        Bench::Timing time_reported_spans()
        {
            Bench::DeviceSpanRecorder recorder;
            std::size_t calls = 0;
            const double time = 0.0;
            return Bench::time_iterations(ReportingBody{&recorder, &K_REPORTED_SPANS, &calls},
                                          ScriptedClock{&time}, &recorder, K_COUNTED);
        }

        /** @brief A benchmark body that returns at once. */
        struct NoOpBody
        {
            /** @brief Does nothing. */
            void operator()(int, char**) const
            {
            }
        };

        /** @brief A benchmark body that throws, to exercise the guard. */
        struct ThrowingBody
        {
            /** @brief Throws a runtime_error. */
            void operator()(int, char**) const
            {
                throw std::runtime_error("refused");
            }
        };

        /** @brief What one measure call over a counting task left behind. */
        struct MeasuredRun
        {
            Bench::Timing timing; /**< The timing measure returned. */
            int runs;             /**< How many times the recorded task ran. */
            bool graph_is_empty;  /**< Whether the graph held no task after measure. */
        };

        /** @brief A task body that counts its runs and orders no work. */
        struct CountingBody
        {
            std::atomic<int>* runs; /**< Receives one per run of the task. */

            /** @brief Adds one to the count and returns an event that is already complete. */
            sycl::event operator()(const KernelPairDispatcher&,
                                   const std::vector<sycl::event>&) const
            {
                runs->fetch_add(1);
                return sycl::event();
            }
        };

        /** @brief Measures a one-task recording on a fresh graph and reports what it left behind. */
        MeasuredRun measure_a_counting_task()
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Engine engine(runtime);
            RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
            Tensor out = engine.create_tensor({4});
            std::atomic<int> runs{0};

            const Bench::Timing timing = Bench::measure(graph, [&]()
            {
                OperandSet operands;
                operands.writes(out);
                TaskDescription description;
                description.name = "counted";
                graph.recorder().record_pair(description, operands, "test",
                                             CountingBody{&runs});
            }, K_COUNTED);

            return MeasuredRun{timing, runs.load(), graph.is_empty()};
        }

        TEST(Small_BenchmarkHarness, ParseSizesReturnsTheArgumentsInOrder)
        {
            char program[] = "bench";
            char first[] = "64";
            char second[] = "1024";
            char* arguments[] = {program, first, second};

            EXPECT_EQ(Bench::parse_sizes(3, arguments, {1}), (std::vector<int64_t>{64, 1024}));
        }

        TEST(Small_BenchmarkHarness, ParseSizesReturnsTheDefaultsWhenNoSizeIsGiven)
        {
            char program[] = "bench";
            char* arguments[] = {program};

            EXPECT_EQ(Bench::parse_sizes(1, arguments, {7, 8}), (std::vector<int64_t>{7, 8}));
        }

        TEST(Small_BenchmarkHarness, ParseSizesRefusesAnArgumentThatIsNotANumber)
        {
            char program[] = "bench";
            char bad[] = "12x";
            char* arguments[] = {program, bad};

            EXPECT_THROW((void)Bench::parse_sizes(2, arguments, {1}), std::invalid_argument);
        }

        TEST(Small_BenchmarkHarness, ParseSizesRefusesZeroAndNegativeSizes)
        {
            char program[] = "bench";
            char zero[] = "0";
            char negative[] = "-3";
            char* with_zero[] = {program, zero};
            char* with_negative[] = {program, negative};

            EXPECT_THROW((void)Bench::parse_sizes(2, with_zero, {1}), std::invalid_argument);
            EXPECT_THROW((void)Bench::parse_sizes(2, with_negative, {1}), std::invalid_argument);
        }

        TEST(Small_BenchmarkHarness, DtypeNameRefusesADtypeTheBenchmarksDoNotRun)
        {
            EXPECT_THROW((void)Bench::dtype_name(Core::DataType::Int32), std::invalid_argument);
        }

        TEST(Small_BenchmarkHarness, TheGuardReturnsSuccessForABodyThatReturns)
        {
            char program[] = "bench";
            char* arguments[] = {program};

            EXPECT_EQ(Bench::run_guarded(NoOpBody{}, 1, arguments), EXIT_SUCCESS);
        }

        TEST(Medium_BenchmarkHarness, DeviceSupportFollowsTheAspectsOfTheDevice)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Engine engine(runtime);
            const sycl::device device = engine.create_tensor({1}).device();

            EXPECT_TRUE(Bench::device_supports(engine, Core::DataType::Float32));
            EXPECT_EQ(Bench::device_supports(engine, Core::DataType::Half),
                      device.has(sycl::aspect::fp16));
            EXPECT_EQ(Bench::device_supports(engine, Core::DataType::Float64),
                      device.has(sycl::aspect::fp64));
        }

        TEST(Medium_BenchmarkHarness, DeviceSupportOfComplex64FollowsTheFp64AspectOfTheDevice)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Engine engine(runtime);
            const sycl::device device = engine.create_tensor({1}).device();

            EXPECT_EQ(Bench::device_supports(engine, Core::DataType::Complex64),
                      device.has(sycl::aspect::fp64));
        }

        TEST(Small_BenchmarkHarness, TimingRunsTheWarmUpAndTheTimedIterations)
        {
            int calls = 0;

            (void)time_on_the_scripted_clock(&calls);

            EXPECT_EQ(calls, K_COUNTED.warmups + K_COUNTED.most_timed);
        }

        TEST(Small_BenchmarkHarness, TimingEndsWhenItsTimeIsSpent)
        {
            const std::vector<double> durations{0.5, 0.5, 4.0, 4.0, 4.0};
            double time = 0.0;
            int calls = 0;

            const Bench::Timing timing =
                Bench::time_iterations(ScriptedBody{&durations, &time, &calls}, ScriptedClock{&time},
                                       nullptr, Bench::IterationBudget{2, 2, 10, 7.0});

            // Two iterations of 4 s after the two warm-ups pass the 7 s.
            EXPECT_EQ(calls, 4);
            EXPECT_EQ(timing.samples, (std::vector<double>{4.0, 4.0}));
        }

        TEST(Small_BenchmarkHarness, TheDeviceIsWorkedBeforeARowAndCheckedAfterIt)
        {
            int calls = 0;
            std::vector<int> calls_at_burst;
            const double time = 0.0;
            Bench::DeviceWarmer warmer(
                [&]
                {
                    calls_at_burst.push_back(calls);
                    return 1.0;
                },
                [] { return 0.0; }, Bench::WarmthPolicy{0.0, 0.0, 0.9});

            (void)Bench::time_iterations(CallCounter{&calls}, ScriptedClock{&time}, nullptr,
                                         K_COUNTED, &warmer);

            EXPECT_EQ(calls_at_burst,
                      (std::vector<int>{0, K_COUNTED.warmups + K_COUNTED.most_timed}));
        }

        TEST(Small_BenchmarkHarness, ARowTheDeviceSlowedDownInIsTimedAgain)
        {
            int calls = 0;

            const Bench::Timing timing = time_between_bursts({1.0, 2.0, 1.0, 1.0}, &calls);

            EXPECT_TRUE(timing.full_speed);
            EXPECT_EQ(calls, 2 * (K_COUNTED.warmups + K_COUNTED.most_timed));
        }

        TEST(Small_BenchmarkHarness, ARowTheDeviceSlowedDownInTwiceIsMarked)
        {
            int calls = 0;

            EXPECT_FALSE(time_between_bursts({1.0, 2.0, 1.0, 2.0}, &calls).full_speed);
        }

        TEST(Small_BenchmarkHarness, TimingReportsTheMeanOfTheMiddlePairForAnEvenCount)
        {
            int calls = 0;

            EXPECT_EQ(time_on_the_scripted_clock(&calls).median_seconds, 5.5);
        }

        TEST(Small_BenchmarkHarness, TimingReportsTheShortestIterationAsTheMinimum)
        {
            int calls = 0;

            EXPECT_EQ(time_on_the_scripted_clock(&calls).min_seconds, 1.0);
        }

        TEST(Small_BenchmarkHarness, TimingReportsTheMedianDeviceSpanOfTheTimedIterations)
        {
            EXPECT_DOUBLE_EQ(time_reported_spans().device_median_seconds.value_or(0.0), 5.5e-6);
        }

        TEST(Small_BenchmarkHarness, TimingHasNoDeviceSpanWhenAnIterationReportsNoRun)
        {
            Bench::DeviceSpanRecorder recorder;
            int calls = 0;
            const double time = 0.0;

            const Bench::Timing timing = Bench::time_iterations(
                CallCounter{&calls}, ScriptedClock{&time}, &recorder, K_COUNTED);

            EXPECT_FALSE(timing.device_median_seconds.has_value());
        }

        TEST(Small_BenchmarkHarness, TheGuardTurnsAThrowIntoAFailureCode)
        {
            char program[] = "bench";
            char* arguments[] = {program};
            std::string message;

            const int code = Bench::run_guarded(ThrowingBody{}, 1, arguments,
                                                [&message](const char* what) { message = what; });

            EXPECT_EQ(code, EXIT_FAILURE);
            EXPECT_EQ(message, "refused");
        }

        TEST(Small_BenchmarkHarness, TheTableHeaderNamesTheColumnsAndTheRateUnit)
        {
            std::ostringstream out;

            const Bench::ResultTable table("GB/s", out);

            EXPECT_EQ(out.str(),
                      "op         dtype            size    median ms       min ms       GB/s\n");
        }

        TEST(Small_BenchmarkHarness, APrintedRowFollowsTheMedianAndTheMinimumInMilliseconds)
        {
            std::ostringstream out;
            const Bench::ResultTable table("GB/s", out);
            out.str("");

            table.print_row("copy", Core::DataType::Float32, 64, Bench::Timing{0.002, 0.001}, 8.0, 2.0);

            EXPECT_EQ(out.str(),
                      "copy       FLOAT32            64        2.000        1.000    2000.00\n");
        }

        TEST(Small_BenchmarkHarness, AShownDeviceColumnNamesDeviceMsBeforeTheRate)
        {
            std::ostringstream out;

            const Bench::ResultTable table("GB/s", Bench::RowFilter(), Bench::DeviceColumn::Shown,
                                           out);

            EXPECT_EQ(out.str(),
                      "op         dtype            size    median ms       min ms    device ms"
                      "       GB/s\n");
        }

        TEST(Small_BenchmarkHarness, AShownDeviceColumnPrintsTheDeviceMedianInMilliseconds)
        {
            std::ostringstream out;
            const Bench::ResultTable table("GB/s", Bench::RowFilter(), Bench::DeviceColumn::Shown,
                                           out);
            out.str("");

            table.print_row("copy", Core::DataType::Float32, 64,
                            Bench::Timing{0.002, 0.001, 0.0005}, 8.0, 2.0);

            EXPECT_EQ(out.str(),
                      "copy       FLOAT32            64        2.000        1.000        0.500"
                      "    2000.00\n");
        }

        TEST(Small_BenchmarkHarness, AShownDeviceColumnPrintsADashForATimingWithoutASpan)
        {
            std::ostringstream out;
            const Bench::ResultTable table("GB/s", Bench::RowFilter(), Bench::DeviceColumn::Shown,
                                           out);
            out.str("");

            table.print_row("copy", Core::DataType::Float32, 64, Bench::Timing{0.002, 0.001}, 8.0,
                            2.0);

            EXPECT_EQ(out.str(),
                      "copy       FLOAT32            64        2.000        1.000            -"
                      "    2000.00\n");
        }

        TEST(Medium_BenchmarkHarness, MeasureRunsOneTaskPerIteration)
        {
            const MeasuredRun measured = measure_a_counting_task();

            EXPECT_EQ(measured.runs, K_COUNTED.warmups + K_COUNTED.most_timed);
        }

        TEST(Medium_BenchmarkHarness, MeasureReportsAMinimumNotAboveTheMedian)
        {
            const MeasuredRun measured = measure_a_counting_task();

            EXPECT_LE(measured.timing.min_seconds, measured.timing.median_seconds);
        }

        TEST(Medium_BenchmarkHarness, MeasureLeavesTheGraphEmpty)
        {
            const MeasuredRun measured = measure_a_counting_task();

            EXPECT_TRUE(measured.graph_is_empty);
        }
        TEST(Small_BenchmarkHarness, DtypeNameNamesBothComplexDtypes)
        {
            EXPECT_STREQ(Bench::dtype_name(Core::DataType::Complex32), "COMPLEX32");
            EXPECT_STREQ(Bench::dtype_name(Core::DataType::Complex64), "COMPLEX64");
        }

        TEST(Small_BenchmarkHarness, DtypeBytesOfAComplexDtypeIsTwoOfItsComponents)
        {
            EXPECT_EQ(Bench::dtype_bytes(Core::DataType::Complex32), 2 * sizeof(float));
            EXPECT_EQ(Bench::dtype_bytes(Core::DataType::Complex64), 2 * sizeof(double));
        }

        TEST(Medium_BenchmarkHarness, FillTensorGivesAComplexElementTheValueAsItsRealPart)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Engine engine(runtime);
            Tensor tensor = engine.create_tensor({3}, Core::DataType::Complex32);

            Bench::fill_tensor(tensor, 2.5);

            EXPECT_EQ(SushiBLAS::IO().to_vector<std::complex<float>>(tensor),
                      (std::vector<std::complex<float>>(3, std::complex<float>(2.5F, 0.0F))));
        }

        TEST(Medium_BenchmarkHarness, SkipUnsupportedRunsAFloat32SectionAndPrintsNothing)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Engine engine(runtime);

            ::testing::internal::CaptureStdout();
            const bool skipped = Bench::skip_unsupported(engine, Core::DataType::Float32, "gemm");

            EXPECT_FALSE(skipped);
            EXPECT_EQ(::testing::internal::GetCapturedStdout(), "");
        }

        TEST(Medium_BenchmarkHarness, RowTimerPrintsOneRowNamedAfterTheTimedOperation)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Engine engine(runtime);
            Tensor out = engine.create_tensor({4});
            std::atomic<int> runs{0};
            std::ostringstream printed;
            const Bench::ResultTable table("GB/s", printed);
            Bench::RowTimer timer(runtime, engine, "test", table);
            printed.str("");

            timer.time("counted", Core::DataType::Float32, 4, 8.0, 2.0, [&]()
            {
                OperandSet operands;
                operands.writes(out);
                TaskDescription description;
                description.name = "counted";
                timer.recorder().record_pair(description, operands, "test", CountingBody{&runs});
            });

            EXPECT_EQ(printed.str().rfind("counted    FLOAT32             4 ", 0), 0U);
            EXPECT_EQ(printed.str().find('\n'), printed.str().size() - 1);
        }

        TEST(Medium_BenchmarkHarness, RowTimerPrepareRunsTheRecordingOnce)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            Engine engine(runtime);
            Tensor out = engine.create_tensor({4});
            std::atomic<int> runs{0};
            std::ostringstream printed;
            const Bench::ResultTable table("GB/s", printed);
            Bench::RowTimer timer(runtime, engine, "test", table);

            timer.prepare([&]()
            {
                OperandSet operands;
                operands.writes(out);
                TaskDescription description;
                description.name = "prepared";
                timer.recorder().record_pair(description, operands, "test", CountingBody{&runs});
            });

            EXPECT_EQ(runs.load(), 1);
        }
    } // namespace Test
} // namespace SushiBLAS
