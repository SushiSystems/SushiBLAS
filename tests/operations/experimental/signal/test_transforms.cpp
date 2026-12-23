/**************************************************************************/
/* test_transforms.cpp                                                    */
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
 * @file test_transforms.cpp
 * @brief Tests TransformsOps::fft and inverse_fft in both forced modes against a direct DFT, and
 * that each wires its operand check to its tensors.
 * @author Mustafa Garip
 */

#include <cmath>
#include <limits>
#include <string>
#include <vector>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <type_traits>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/api/graph/graph.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/late_count_hold.hpp>
#include <SushiBLAS/engine/runtime_scratch_source.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/scalar_dtype.hpp>
#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/experimental/signal/transforms.hpp>
#include "support/forced_mode_checks.hpp"
#include "support/seeded_values.hpp"
#include "tolerance.hpp"
namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the direct forward DFT of the entries of shape, in long double. */
            std::vector<std::complex<double>>
            direct_dft(const std::vector<std::complex<double>>& in, const FftShape& shape)
            {
                const long double pi = 3.141592653589793238462643383279502884L;
                const std::size_t entry = shape.rows * shape.columns;
                std::vector<std::complex<double>> out(in.size());
                for (std::size_t b = 0; b < shape.batch; ++b)
                    for (std::size_t u = 0; u < shape.rows; ++u)
                        for (std::size_t v = 0; v < shape.columns; ++v)
                        {
                            long double re = 0.0L;
                            long double im = 0.0L;
                            for (std::size_t r = 0; r < shape.rows; ++r)
                                for (std::size_t k = 0; k < shape.columns; ++k)
                                {
                                    const long double angle =
                                        -2.0L * pi *
                                        (static_cast<long double>((u * r) % shape.rows) /
                                             shape.rows +
                                         static_cast<long double>((v * k) % shape.columns) /
                                             shape.columns);
                                    const std::complex<double> x =
                                        in[b * entry + r * shape.columns + k];
                                    re += x.real() * std::cos(angle) - x.imag() * std::sin(angle);
                                    im += x.real() * std::sin(angle) + x.imag() * std::cos(angle);
                                }
                            out[b * entry + u * shape.columns + v] = {static_cast<double>(re),
                                                                      static_cast<double>(im)};
                        }
                return out;
            }

            /** @brief Returns the sum of |x| over the entry `batch` of the inputs of shape. */
            double entry_magnitude(const std::vector<std::complex<double>>& in, const FftShape& shape,
                                   std::size_t batch)
            {
                const std::size_t entry = shape.rows * shape.columns;
                double sum = 0.0;
                for (std::size_t i = 0; i < entry; ++i)
                    sum += std::abs(in[batch * entry + i]);
                return sum;
            }

            /** @brief Returns a rank-1 tensor holding elements. */
            template<typename E>
            Tensor tensor_of(Engine& engine, const std::vector<E>& elements)
            {
                Tensor t = engine.create_tensor({static_cast<int64_t>(elements.size())},
                                                sushiblas_dtype<E>());
                SushiBLAS::IO().from_vector(t, elements);
                return t;
            }

            /** @brief Returns the 1-D, Bluestein, 2-D and batched shapes every mode runs. */
            std::vector<FftShape> shapes(FftKind kind)
            {
                return {{1, 16, 1, kind}, {1, 12, 2, kind}, {4, 6, 2, kind}, {3, 7, 1, kind}};
            }

            /** @brief Returns the label a failure message gives a shape. */
            std::string shape_label(const FftShape& shape)
            {
                return std::to_string(shape.rows) + "x" + std::to_string(shape.columns);
            }

            /**
             * @brief Expects a computed value to equal the exact one within n·u·sum|x|.
             * @param magnitude The sum of the magnitudes of the inputs of the entry.
             * @param shape The shape; the transform sums rows * columns products per value.
             */
            template<typename T>
            void expect_transform_value(double computed, double exact, double magnitude,
                                        const FftShape& shape)
            {
                EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_sum_error<T>(
                    computed, exact, magnitude, shape.rows * shape.columns)));
            }

            /** @brief Expects the complex forward transform of shape to match the direct DFT in mode. */
            template<typename T>
            void expect_complex_forward_of(Engine& engine, const FftShape& shape, ExecutionMode mode)
            {
                using C = std::complex<T>;
                SCOPED_TRACE(trace_of(shape_label(shape), mode));
                engine.set_mode(mode);

                const std::size_t count = shape.batch * shape.rows * shape.columns;
                const std::vector<double> raw = seeded_values<double>(2 * count, 51);
                std::vector<C> input(count);
                std::vector<std::complex<double>> exact(count);
                for (std::size_t i = 0; i < count; ++i)
                {
                    input[i] = C(static_cast<T>(raw[2 * i]), static_cast<T>(raw[2 * i + 1]));
                    exact[i] = {input[i].real(), input[i].imag()};
                }
                const std::vector<std::complex<double>> expected = direct_dft(exact, shape);

                const Tensor in = tensor_of(engine, input);
                Tensor out = tensor_of(engine, std::vector<C>(count, C(7)));
                RecordingFixture graph(TestEnvironment::runtime(), engine);
                TransformsOps(graph.recorder()).fft(in, out, shape);
                graph.run().value();

                const std::vector<C> got = SushiBLAS::IO().to_vector<C>(out);
                const std::size_t entry = shape.rows * shape.columns;
                for (std::size_t i = 0; i < count; ++i)
                {
                    const double magnitude = entry_magnitude(exact, shape, i / entry);
                    expect_transform_value<T>(got[i].real(), expected[i].real(), magnitude, shape);
                    expect_transform_value<T>(got[i].imag(), expected[i].imag(), magnitude, shape);
                }
            }

            /** @brief Expects the complex forward transform to match the direct DFT in every shape in mode. */
            template<typename T>
            void expect_complex_forward(Engine& engine, ExecutionMode mode)
            {
                for (const FftShape& shape : shapes(FftKind::ComplexToComplex))
                    expect_complex_forward_of<T>(engine, shape, mode);
            }

            /** @brief Holds what the real transform and its inverse wrote for one shape. */
            template<typename T>
            struct RealRun
            {
                std::vector<T> input;                      /**< The real samples. */
                std::vector<std::complex<double>> exact;   /**< The samples as complex doubles. */
                std::vector<std::complex<T>> half_spectrum; /**< The half spectrum fft wrote. */
                std::vector<T> samples;                    /**< The samples inverse_fft recovered. */
            };

            /** @brief Runs fft then inverse_fft over the real samples of shape in mode. */
            template<typename T>
            RealRun<T> run_real(Engine& engine, const FftShape& shape, ExecutionMode mode)
            {
                using C = std::complex<T>;
                engine.set_mode(mode);

                const std::size_t count = shape.batch * shape.rows * shape.columns;
                const std::size_t spectrum_count = shape.batch * shape.rows * (shape.columns / 2 + 1);
                const std::vector<double> raw = seeded_values<double>(count, 52);

                RealRun<T> run;
                run.input = std::vector<T>(raw.begin(), raw.end());
                run.exact.resize(count);
                for (std::size_t i = 0; i < count; ++i)
                    run.exact[i] = {static_cast<double>(run.input[i]), 0.0};

                const Tensor in = tensor_of(engine, run.input);
                Tensor spectrum = tensor_of(engine, std::vector<C>(spectrum_count, C(7)));
                Tensor back = tensor_of(engine, std::vector<T>(count, T(7)));
                RecordingFixture graph(TestEnvironment::runtime(), engine);
                TransformsOps view(graph.recorder());
                view.fft(in, spectrum, shape);
                view.inverse_fft(spectrum, back, shape);
                graph.run().value();

                run.half_spectrum = SushiBLAS::IO().to_vector<C>(spectrum);
                run.samples = SushiBLAS::IO().to_vector<T>(back);
                return run;
            }

            /** @brief Expects the half spectrum of every real shape to match the direct DFT in mode. */
            template<typename T>
            void expect_real_forward(Engine& engine, ExecutionMode mode)
            {
                for (const FftShape& shape : shapes(FftKind::RealToComplex))
                {
                    SCOPED_TRACE(trace_of(shape_label(shape), mode));
                    const RealRun<T> run = run_real<T>(engine, shape, mode);
                    const std::vector<std::complex<double>> full = direct_dft(run.exact, shape);
                    const std::size_t width = shape.columns / 2 + 1;

                    for (std::size_t line = 0; line < shape.batch * shape.rows; ++line)
                    {
                        const double magnitude = entry_magnitude(run.exact, shape, line / shape.rows);
                        for (std::size_t k = 0; k < width; ++k)
                        {
                            const std::complex<T> g = run.half_spectrum[line * width + k];
                            const std::complex<double> e = full[line * shape.columns + k];
                            expect_transform_value<T>(g.real(), e.real(), magnitude, shape);
                            expect_transform_value<T>(g.imag(), e.imag(), magnitude, shape);
                        }
                    }
                }
            }

            /** @brief Expects the inverse of the real transform to recover the samples of every shape in mode. */
            template<typename T>
            void expect_real_round_trip(Engine& engine, ExecutionMode mode)
            {
                for (const FftShape& shape : shapes(FftKind::RealToComplex))
                {
                    SCOPED_TRACE(trace_of(shape_label(shape), mode));
                    const RealRun<T> run = run_real<T>(engine, shape, mode);
                    const std::size_t entry = shape.rows * shape.columns;

                    for (std::size_t i = 0; i < run.input.size(); ++i)
                        expect_transform_value<T>(run.samples[i], run.input[i],
                                                  entry_magnitude(run.exact, shape, i / entry), shape);
                }
            }

            /**
             * @brief Returns the forward DFT of each line of @p length values in @p in, by a
             *        radix-2 transform in long double.
             * @pre length is a power of two.
             */
            std::vector<std::complex<double>> radix_two_dft(
                const std::vector<std::complex<double>>& in, std::size_t length)
            {
                using L = std::complex<long double>;
                const long double pi = 3.141592653589793238462643383279502884L;
                std::size_t bits = 0;
                while ((std::size_t{1} << bits) < length)
                    ++bits;
                std::vector<std::complex<double>> out(in.size());
                std::vector<L> line(length);
                for (std::size_t first = 0; first < in.size(); first += length)
                {
                    for (std::size_t i = 0; i < length; ++i)
                    {
                        std::size_t reversed = 0;
                        for (std::size_t b = 0; b < bits; ++b)
                            reversed |= ((i >> b) & 1U) << (bits - 1 - b);
                        line[reversed] = L(in[first + i].real(), in[first + i].imag());
                    }
                    for (std::size_t half = 1; half < length; half *= 2)
                        for (std::size_t start = 0; start < length; start += 2 * half)
                            for (std::size_t k = 0; k < half; ++k)
                            {
                                const long double angle = -pi * static_cast<long double>(k) /
                                                          static_cast<long double>(half);
                                const L top = line[start + k];
                                const L bottom =
                                    line[start + k + half] * L(std::cos(angle), std::sin(angle));
                                line[start + k] = top + bottom;
                                line[start + k + half] = top - bottom;
                            }
                    for (std::size_t i = 0; i < length; ++i)
                        out[first + i] = {static_cast<double>(line[i].real()),
                                          static_cast<double>(line[i].imag())};
                }
                return out;
            }

            /**
             * @brief Expects each line's error norm within 8 log2(n) u of the exact line's norm,
             *        the bound of a radix-2 transform with accurate twiddles.
             */
            template<typename T>
            void expect_lines_within_fft_bound(const std::vector<std::complex<T>>& got,
                                               const std::vector<std::complex<double>>& exact,
                                               std::size_t length)
            {
                const double unit = static_cast<double>(std::numeric_limits<T>::epsilon()) / 2.0;
                const double depth = std::log2(static_cast<double>(length));
                for (std::size_t first = 0; first < exact.size(); first += length)
                {
                    double error = 0.0;
                    double norm = 0.0;
                    for (std::size_t i = first; i < first + length; ++i)
                    {
                        const std::complex<double> g{got[i].real(), got[i].imag()};
                        error += std::norm(g - exact[i]);
                        norm += std::norm(exact[i]);
                    }
                    EXPECT_LE(std::sqrt(error), 8.0 * depth * unit * std::sqrt(norm))
                        << "line starting at " << first;
                }
            }

            /** @brief Returns @p count complex values of type T from fixed pseudo-random parts. */
            template<typename T>
            std::vector<std::complex<T>> complex_values(std::size_t count, unsigned seed)
            {
                const std::vector<double> raw = seeded_values<double>(2 * count, seed);
                std::vector<std::complex<T>> out(count);
                for (std::size_t i = 0; i < count; ++i)
                    out[i] = std::complex<T>(static_cast<T>(raw[2 * i]),
                                             static_cast<T>(raw[2 * i + 1]));
                return out;
            }

            /** @brief Returns @p in widened to complex doubles. */
            template<typename T>
            std::vector<std::complex<double>> widened(const std::vector<std::complex<T>>& in)
            {
                std::vector<std::complex<double>> out(in.size());
                for (std::size_t i = 0; i < in.size(); ++i)
                    out[i] = {in[i].real(), in[i].imag()};
                return out;
            }

            /** @brief Expects the forward transform of two lines of @p length to meet the bound. */
            template<typename T>
            void expect_long_forward(Engine& engine, std::size_t length, ExecutionMode mode)
            {
                using C = std::complex<T>;
                SCOPED_TRACE(trace_of(std::to_string(length), mode));
                engine.set_mode(mode);
                const FftShape shape{1, length, 2, FftKind::ComplexToComplex};
                const std::vector<C> input = complex_values<T>(2 * length, 53);

                const Tensor in = tensor_of(engine, input);
                Tensor out = tensor_of(engine, std::vector<C>(2 * length, C(7)));
                RecordingFixture graph(TestEnvironment::runtime(), engine);
                TransformsOps(graph.recorder()).fft(in, out, shape);
                graph.run().value();

                expect_lines_within_fft_bound<T>(SushiBLAS::IO().to_vector<C>(out),
                                                 radix_two_dft(widened(input), length), length);
            }

            /** @brief Returns the scalar dtype of the operands of a transform over T. */
            template<typename T>
            Core::DataType scalar_of()
            {
                return std::is_same_v<T, double> ? Core::DataType::Float64
                                                 : Core::DataType::Float32;
            }
        } // namespace

        /** @brief Runs the transforms in one scalar type, skipped where the device lacks it. */
        template<typename T>
        class Medium_TransformsTyped : public SushiBLASTest
        {
            protected:
                /** @brief Builds the engine and skips the case on a device without T's aspect. */
                void SetUp() override
                {
                    SushiBLASTest::SetUp();
                    if (!device_computes<T>())
                        GTEST_SKIP() << "the device does not report the aspect this dtype needs";
                }
        };

        using TransformScalars = ::testing::Types<float, double>;
        SB_TYPED_TEST_SUITE(Medium_TransformsTyped, TransformScalars);

        /** @brief Runs the refusals, which fix one scalar type. */
        class Medium_Transforms : public SushiBLASTest
        {

        };

        TYPED_TEST(Medium_TransformsTyped, ComplexForwardMatchesTheDirectDFTInBothModes)
        {
            in_each_forced_mode([&](ExecutionMode mode)
                                { expect_complex_forward<TypeParam>(*this->engine, mode); });
        }

        /** @brief Tests that the half spectrum of a real signal matches the direct DFT. */
        TYPED_TEST(Medium_TransformsTyped, RealForwardMatchesTheDirectDFT)
        {
            in_each_forced_mode([&](ExecutionMode mode)
                                { expect_real_forward<TypeParam>(*this->engine, mode); });
        }

        /** @brief Tests that the inverse of the real transform recovers the samples. */
        TYPED_TEST(Medium_TransformsTyped, RealInverseRoundTrips)
        {
            in_each_forced_mode([&](ExecutionMode mode)
                                { expect_real_round_trip<TypeParam>(*this->engine, mode); });
        }

        /** @brief Tests the two-pass lengths against a radix-2 transform in long double. */
        TYPED_TEST(Medium_TransformsTyped, LongForwardMeetsTheRadixTwoBound)
        {
            in_each_forced_mode([&](ExecutionMode mode)
                                {
                                    expect_long_forward<TypeParam>(*this->engine, 8192, mode);
                                    expect_long_forward<TypeParam>(*this->engine, 16384, mode);
                                });
        }

        /** @brief Tests that one plan serves two transforms of its shape. */
        TYPED_TEST(Medium_TransformsTyped, APlanServesEveryTransformOfItsShape)
        {
            using C = std::complex<TypeParam>;
            Engine& engine = *this->engine;
            const FftShape shape{1, 16, 2, FftKind::ComplexToComplex};
            const FftPlan plan(shape, scalar_of<TypeParam>());
            const std::vector<C> first = complex_values<TypeParam>(32, 54);
            const std::vector<C> second = complex_values<TypeParam>(32, 55);
            const Tensor in_first = tensor_of(engine, first);
            const Tensor in_second = tensor_of(engine, second);
            Tensor out_first = tensor_of(engine, std::vector<C>(32, C(7)));
            Tensor out_second = tensor_of(engine, std::vector<C>(32, C(7)));
            RecordingFixture graph(TestEnvironment::runtime(), engine);
            TransformsOps view(graph.recorder());

            view.fft(in_first, out_first, plan);
            view.fft(in_second, out_second, plan);
            graph.run().value();

            expect_lines_within_fft_bound<TypeParam>(SushiBLAS::IO().to_vector<C>(out_first),
                                                     direct_dft(widened(first), shape), 16);
            expect_lines_within_fft_bound<TypeParam>(SushiBLAS::IO().to_vector<C>(out_second),
                                                     direct_dft(widened(second), shape), 16);
        }

        TEST_F(Medium_Transforms, RefusesAPlanOfAnotherScalar)
        {
            Engine& engine = *this->engine;
            const FftShape shape{1, 4, 1, FftKind::ComplexToComplex};
            const FftPlan plan(shape, Core::DataType::Float64);
            const Tensor in = tensor_of(engine, std::vector<std::complex<float>>(4));
            Tensor out = tensor_of(engine, std::vector<std::complex<float>>(4));
            RecordingFixture graph(TestEnvironment::runtime(), engine);

            expect_refusal([&] { TransformsOps(graph.recorder()).fft(in, out, plan); },
                           "signal.fft", "plan");
        }

        TEST_F(Medium_Transforms, RefusesAPlanOfAnEmptyShape)
        {
            const FftShape shape{1, 0, 1, FftKind::ComplexToComplex};

            expect_refusal([&] { static_cast<void>(FftPlan(shape, Core::DataType::Float32)); },
                           "signal.fft_plan", "shape");
        }

        TEST_F(Medium_Transforms, RefusesAMismatchedDtype)
        {
            Engine& engine = *this->engine;
            const FftShape shape{1, 4, 1, FftKind::ComplexToComplex};
            const Tensor in = tensor_of(engine, std::vector<float>(4, 0.0f));
            Tensor out = tensor_of(engine, std::vector<std::complex<float>>(4));
            RecordingFixture graph(TestEnvironment::runtime(), engine);

            expect_refusal([&] { TransformsOps(graph.recorder()).fft(in, out, shape); },
                           "signal.fft", "input");
        }

        TEST_F(Medium_Transforms, RefusesAnEmptyShape)
        {
            Engine& engine = *this->engine;
            const FftShape shape{1, 0, 1, FftKind::ComplexToComplex};
            const Tensor in = tensor_of(engine, std::vector<std::complex<float>>(1));
            Tensor out = tensor_of(engine, std::vector<std::complex<float>>(1));
            RecordingFixture graph(TestEnvironment::runtime(), engine);

            expect_refusal([&] { TransformsOps(graph.recorder()).inverse_fft(in, out, shape); },
                           "signal.inverse_fft", "shape");
        }

        /** @brief Runs the transform tests that guard the tables of a replayed transform. */
        class Medium_Regression_Transforms : public Medium_Transforms
        {

        };

        /**
         * @brief Tests that each run of a replayed transform meets the bound when a transform of
         *        other tables leases scratch between its runs.
         */
        TEST_F(Medium_Regression_Transforms, EachRunOfAReplayedTransformMeetsTheBound)
        {
            using C = std::complex<float>;
            Engine& engine = *this->engine;
            SushiRuntime::Runtime& runtime = TestEnvironment::runtime();
            SushiRuntime::Graph replayed = runtime.graph();
            SushiRuntime::Graph between = runtime.graph();
            RuntimeScratchSource scratch_source(runtime);
            ScratchPool scratch_pool(scratch_source);
            LateCountHold late_counts(runtime);
            // Lengths 8 and 4 lease 68 and 36 bytes with the fold counter, one scratch class.
            const FftShape eight{1, 8, 4, FftKind::ComplexToComplex};
            const FftShape four{1, 4, 8, FftKind::ComplexToComplex};
            const std::vector<C> input = complex_values<float>(32, 56);
            const Tensor in = tensor_of(engine, input);
            const Tensor in_between = tensor_of(engine, complex_values<float>(32, 57));
            Tensor out = tensor_of(engine, std::vector<C>(32, C(7)));
            TaskRecorder replayed_recorder(replayed.recorder(), scratch_pool, late_counts,
                                           ExecutionMode::ForceSYCL);
            TaskRecorder between_recorder(between.recorder(), scratch_pool, late_counts,
                                          ExecutionMode::ForceSYCL);
            TransformsOps(replayed_recorder).fft(in, out, eight);
            TransformsOps(between_recorder).fft(in_between, out, four);
            SushiRuntime::RunReport report;

            ASSERT_TRUE(replayed.run(report));
            const std::vector<C> first_run = SushiBLAS::IO().to_vector<C>(out);
            ASSERT_TRUE(between.run(report));
            ASSERT_TRUE(replayed.run(report));

            const std::vector<std::complex<double>> exact = direct_dft(widened(input), eight);
            expect_lines_within_fft_bound<float>(first_run, exact, 8);
            expect_lines_within_fft_bound<float>(SushiBLAS::IO().to_vector<C>(out), exact, 8);
        }
    } // namespace Test
} // namespace SushiBLAS
