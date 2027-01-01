/**************************************************************************/
/* test_spatial_convolution.cpp                                           */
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
 * @file test_spatial_convolution.cpp
 * @brief Tests the convolution, its bias and activation and its two gradients in both forced modes.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/graph_probe/host_graph_probe.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "support/forced_mode_checks.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Core::DataType;
            using Spatial::ActivationKind;

            /** @brief Holds the shape of one convolution, its output extents stated. */
            struct ConvolutionCase
            {
                /** @brief Returns the elements of the image. */
                [[nodiscard]] std::size_t input_elements() const noexcept
                {
                    return static_cast<std::size_t>(batch * in_h * in_w * channels);
                }

                /** @brief Returns the elements of the filter bank. */
                [[nodiscard]] std::size_t bank_elements() const noexcept
                {
                    return static_cast<std::size_t>(filters * g.kernel_h * g.kernel_w * channels);
                }

                /** @brief Returns the elements of the output. */
                [[nodiscard]] std::size_t output_elements() const noexcept
                {
                    return static_cast<std::size_t>(batch * out_h * out_w * filters);
                }

                const char* name;        /**< The case's suffix. */
                int64_t batch;           /**< Images. */
                int64_t in_h;            /**< Rows of an image. */
                int64_t in_w;            /**< Columns of an image. */
                int64_t channels;        /**< Channels of the image. */
                int64_t filters;         /**< Channels of the output. */
                int64_t out_h;           /**< Rows of the output. */
                int64_t out_w;           /**< Columns of the output. */
                Spatial::ConvGeometry g; /**< The window. */
            };

            /** @brief Names a case by its shape and its element type. */
            std::string typed_case_name(
                const ::testing::TestParamInfo<std::tuple<ConvolutionCase, DataType>>& info)
            {
                const char* type = std::get<1>(info.param) == DataType::Half ? "Half" : "Float32";
                return std::string(std::get<0>(info.param).name) + type;
            }

            /**
             * @brief Holds the cases. The channels are a multiple of four or of eight in some and
             *        not in the others, which decides how the device reads a run.
             */
            const ConvolutionCase K_CASES[] = {
                {"OddChannels", 2, 9, 8, 3, 5, 9, 8, {3, 3, 1, 1, 1, 1, 1, 1}},
                {"StrideTwo", 2, 16, 12, 8, 20, 8, 6, {3, 3, 2, 2, 1, 1, 1, 1}},
                {"OneTap", 2, 10, 10, 12, 16, 10, 10, {1, 1, 1, 1, 1, 1, 0, 0}},
                {"OneTapOfStrideTwo", 1, 7, 6, 4, 6, 4, 3, {1, 1, 2, 2, 1, 1, 0, 0}},
                {"Dilated", 1, 12, 13, 4, 8, 12, 13, {3, 3, 1, 1, 2, 2, 2, 2}},
                {"StridedRunsOfEight", 2, 17, 15, 16, 24, 9, 8, {3, 3, 2, 2, 1, 1, 1, 1}},
                {"ManyTiles", 1, 48, 48, 16, 72, 48, 48, {3, 3, 1, 1, 1, 1, 1, 1}}};

            /** @brief Visits the offsets `(window, tap element, input element)` of live taps. */
            template<typename Visit>
            void for_each_live_tap(const ConvolutionCase& c, Visit&& visit)
            {
                for (int64_t n = 0; n < c.batch; ++n)
                for (int64_t i = 0; i < c.out_h; ++i)
                for (int64_t j = 0; j < c.out_w; ++j)
                for (int64_t r = 0; r < c.g.kernel_h; ++r)
                for (int64_t s = 0; s < c.g.kernel_w; ++s)
                {
                    const int64_t h = i * c.g.stride_h - c.g.pad_top + r * c.g.dilation_h;
                    const int64_t w = j * c.g.stride_w - c.g.pad_left + s * c.g.dilation_w;
                    if (h < 0 || h >= c.in_h || w < 0 || w >= c.in_w)
                        continue;
                    visit(static_cast<std::size_t>((n * c.out_h + i) * c.out_w + j),
                          static_cast<std::size_t>((r * c.g.kernel_w + s) * c.channels),
                          static_cast<std::size_t>(((n * c.in_h + h) * c.in_w + w) * c.channels));
                }
            }

            /** @brief Returns the sums the formula of a convolution gives. */
            std::vector<float> sums_by_formula(const ConvolutionCase& c,
                                               const std::vector<float>& x,
                                               const std::vector<float>& weights)
            {
                const std::size_t filters = static_cast<std::size_t>(c.filters);
                const std::size_t patch = c.bank_elements() / filters;
                std::vector<float> out(c.output_elements(), 0.0f);
                for_each_live_tap(c, [&](std::size_t window, std::size_t tap, std::size_t pixel)
                {
                    for (std::size_t f = 0; f < filters; ++f)
                        for (std::size_t ch = 0; ch < static_cast<std::size_t>(c.channels); ++ch)
                            out[window * filters + f] +=
                                x[pixel + ch] * weights[f * patch + tap + ch];
                });
                return out;
            }

            /** @brief Returns the input gradient a scatter over the taps gives. */
            std::vector<float> input_gradient_by_scatter(const ConvolutionCase& c,
                                                         const std::vector<float>& dy,
                                                         const std::vector<float>& weights)
            {
                const std::size_t filters = static_cast<std::size_t>(c.filters);
                const std::size_t patch = c.bank_elements() / filters;
                std::vector<float> dx(c.input_elements(), 0.0f);
                for_each_live_tap(c, [&](std::size_t window, std::size_t tap, std::size_t pixel)
                {
                    for (std::size_t f = 0; f < filters; ++f)
                        for (std::size_t ch = 0; ch < static_cast<std::size_t>(c.channels); ++ch)
                            dx[pixel + ch] +=
                                dy[window * filters + f] * weights[f * patch + tap + ch];
                });
                return dx;
            }

            /** @brief Returns the filter gradient the formula gives. */
            std::vector<float> filter_gradient_by_formula(const ConvolutionCase& c,
                                                          const std::vector<float>& dy,
                                                          const std::vector<float>& x)
            {
                const std::size_t filters = static_cast<std::size_t>(c.filters);
                const std::size_t patch = c.bank_elements() / filters;
                std::vector<float> dweights(c.bank_elements(), 0.0f);
                for_each_live_tap(c, [&](std::size_t window, std::size_t tap, std::size_t pixel)
                {
                    for (std::size_t f = 0; f < filters; ++f)
                        for (std::size_t ch = 0; ch < static_cast<std::size_t>(c.channels); ++ch)
                            dweights[f * patch + tap + ch] +=
                                dy[window * filters + f] * x[pixel + ch];
                });
                return dweights;
            }
        } // namespace

        /** @brief Convolves an image on a recorder that lets the device round FLOAT32 factors. */
        class Medium_SpatialConvolutionPrecision : public SushiBLASTest
        {
            protected:
                /** @brief Returns what 16 filters of ones give for an image of @p value. */
                [[nodiscard]] std::vector<float> summed_channels(Core::ProductPrecision precision,
                                                                 float value)
                {
                    set_mode(ExecutionMode::ForceSYCL);
                    const Tensor in = create_initialized_tensor<float>(
                        {1, 32, 32, 12}, std::vector<float>(32 * 32 * 12, value));
                    const Tensor weights = create_initialized_tensor<float>(
                        {16, 1, 1, 12}, std::vector<float>(16 * 12, 1.0f));
                    Tensor out = create_initialized_tensor<float>(
                        {1, 32, 32, 16}, std::vector<float>(32 * 32 * 16, 7.0f));
                    RecordingFixture graph(TestEnvironment::runtime(), *engine);
                    graph.recorder().set_product_precision(precision);
                    SpatialOps(graph.recorder())
                        .convolution(in, weights, nullptr, out, {1, 1, 1, 1, 1, 1, 0, 0});
                    graph.run().value();
                    return SushiBLAS::IO().to_vector<float>(out);
                }
        };

        TEST_F(Medium_SpatialConvolutionPrecision, TheRecorderDecidesWhetherFactorsAreRounded)
        {
            const Device::Profile& profile = Device::profile_for(TestEnvironment::queue());
            if (!Kernels::K_COMPILES_TENSOR_FLOAT ||
                profile.matrix_unit != Device::MatrixUnit::NvidiaMmaSm80)
                GTEST_SKIP() << "the device has no FLOAT32 matrix units";

            // 1 + 2^-13 has 14 significant bits, and its nearest value of 11 bits is 1.
            const float value = 1.0f + 0x1p-13f;
            EXPECT_EQ(summed_channels(Core::ProductPrecision::Float32, value),
                      std::vector<float>(32 * 32 * 16, 12.0f * value));
            EXPECT_EQ(summed_channels(Core::ProductPrecision::TensorFloat32, value),
                      std::vector<float>(32 * 32 * 16, 12.0f));
        }

        /** @brief Names a convolution and the element type of its operands. */
        using TypedConvolution = std::tuple<ConvolutionCase, DataType>;

        /**
         * @brief Runs the three operations over small integers, whose sums a float holds and a
         *        HALF operation rounds once.
         */
        class Medium_SpatialConvolution : public SushiBLASTest,
                                          public ::testing::WithParamInterface<TypedConvolution>
        {
            protected:
                /** @brief Returns the convolution of the case. */
                [[nodiscard]] static const ConvolutionCase& shape()
                {
                    return std::get<0>(GetParam());
                }

                /** @brief Returns a tensor of the case's element type holding @p values. */
                [[nodiscard]] Tensor tensor_of(std::initializer_list<int64_t> dims,
                                               const std::vector<float>& values)
                {
                    if (std::get<1>(GetParam()) == DataType::Float32)
                        return create_initialized_tensor<float>(dims, values);
                    return create_initialized_tensor<sycl::half>(
                        dims, std::vector<sycl::half>(values.begin(), values.end()));
                }

                /** @brief Returns the elements of a tensor of the case's element type. */
                [[nodiscard]] static std::vector<float> values_of(const Tensor& t)
                {
                    if (std::get<1>(GetParam()) == DataType::Float32)
                        return SushiBLAS::IO().to_vector<float>(t);
                    const std::vector<sycl::half> halves =
                        SushiBLAS::IO().to_vector<sycl::half>(t);
                    return std::vector<float>(halves.begin(), halves.end());
                }

                /** @brief Returns exact sums as the case's element type holds them. */
                [[nodiscard]] static std::vector<float> rounded(std::vector<float> exact)
                {
                    if (std::get<1>(GetParam()) == DataType::Half)
                        std::transform(exact.begin(), exact.end(), exact.begin(),
                                       [](float x) { return static_cast<float>(sycl::half(x)); });
                    return exact;
                }

                /** @brief Returns the image, or its gradient, holding @p values. */
                [[nodiscard]] Tensor image_of(const std::vector<float>& values)
                {
                    const ConvolutionCase& c = shape();
                    return tensor_of({c.batch, c.in_h, c.in_w, c.channels}, values);
                }

                /** @brief Returns the filter bank, or its gradient, holding @p values. */
                [[nodiscard]] Tensor bank_of(const std::vector<float>& values)
                {
                    const ConvolutionCase& c = shape();
                    return tensor_of({c.filters, c.g.kernel_h, c.g.kernel_w, c.channels}, values);
                }

                /** @brief Returns the output, or its gradient, holding @p values. */
                [[nodiscard]] Tensor output_of(const std::vector<float>& values)
                {
                    const ConvolutionCase& c = shape();
                    return tensor_of({c.batch, c.out_h, c.out_w, c.filters}, values);
                }

                /** @brief Records @p record on a graph in @p mode and runs it. */
                void run(ExecutionMode mode, const std::function<void(SpatialOps&)>& record)
                {
                    set_mode(mode);
                    RecordingFixture graph(TestEnvironment::runtime(), *engine);
                    SpatialOps ops(graph.recorder());
                    record(ops);
                    graph.run().value();
                }

                /// @brief Input elements of the case.
                std::vector<float> x = small_integers<float>(shape().input_elements(), 1);

                /// @brief Weights of the case.
                std::vector<float> w = small_integers<float>(shape().bank_elements(), 2);

                /// @brief The gradient of the case's output.
                std::vector<float> dy = small_integers<float>(shape().output_elements(), 3);
        };

        TEST_P(Medium_SpatialConvolution, TheSumsMatchTheFormula)
        {
            const ConvolutionCase& c = shape();
            const std::vector<float> expected = sums_by_formula(c, x, w);

            in_each_forced_mode([&](ExecutionMode mode)
            {
                const Tensor in = image_of(x);
                const Tensor weights = bank_of(w);
                Tensor out = output_of(std::vector<float>(expected.size(), 7.0f));
                run(mode,
                    [&](SpatialOps& ops) { ops.convolution(in, weights, nullptr, out, c.g); });
                EXPECT_EQ(values_of(out), rounded(expected));
            });
        }

        TEST_P(Medium_SpatialConvolution, TheBiasIsAddedBeforeTheActivation)
        {
            const ConvolutionCase& c = shape();
            std::vector<float> expected = sums_by_formula(c, x, w);
            for (float& value : expected)
                value = value - 2.0f > 0.0f ? value - 2.0f : 0.25f * (value - 2.0f);

            in_each_forced_mode([&](ExecutionMode mode)
            {
                const Tensor in = image_of(x);
                const Tensor weights = bank_of(w);
                const Tensor bias = tensor_of(
                    {c.filters}, std::vector<float>(static_cast<std::size_t>(c.filters), -2.0f));
                Tensor out = output_of(std::vector<float>(expected.size(), 7.0f));
                run(mode, [&](SpatialOps& ops)
                {
                    ops.convolution(in, weights, &bias, out, c.g,
                                    {ActivationKind::LeakyReLU, 0.25f});
                });
                EXPECT_EQ(values_of(out), rounded(expected));
            });
        }

        TEST_P(Medium_SpatialConvolution, TheInputGradientMatchesAScatter)
        {
            const ConvolutionCase& c = shape();
            const std::vector<float> expected = input_gradient_by_scatter(c, dy, w);

            in_each_forced_mode([&](ExecutionMode mode)
            {
                const Tensor gradient = output_of(dy);
                const Tensor weights = bank_of(w);
                Tensor dx = image_of(std::vector<float>(expected.size(), 7.0f));
                run(mode, [&](SpatialOps& ops)
                {
                    ops.convolution_backward(gradient, weights, dx, c.g);
                });
                EXPECT_EQ(values_of(dx), rounded(expected));
            });
        }

        TEST_P(Medium_SpatialConvolution, TheFilterGradientMatchesTheFormula)
        {
            const ConvolutionCase& c = shape();
            const std::vector<float> expected = filter_gradient_by_formula(c, dy, x);

            in_each_forced_mode([&](ExecutionMode mode)
            {
                const Tensor gradient = output_of(dy);
                const Tensor in = image_of(x);
                Tensor dweights = bank_of(std::vector<float>(expected.size(), 7.0f));
                run(mode, [&](SpatialOps& ops)
                {
                    ops.convolution_weights_backward(gradient, in, dweights, c.g);
                });
                EXPECT_EQ(values_of(dweights), rounded(expected));
            });
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SpatialConvolution,
                                 ::testing::Combine(::testing::ValuesIn(K_CASES),
                                                    ::testing::Values(DataType::Float32,
                                                                      DataType::Half)),
                                 typed_case_name);

        /** @brief Records convolutions on a host engine, which runs no device kernel. */
        class Small_SpatialConvolution : public HostEngineTest
        {
            protected:
                /** @brief Returns a FLOAT32 tensor of @p dims. */
                [[nodiscard]] Tensor floats(std::initializer_list<int64_t> dims)
                {
                    return engine->create_tensor(dims, DataType::Float32);
                }

                /** @brief The window of every case: 3 x 3 padded by one. */
                Spatial::ConvGeometry g{3, 3, 1, 1, 1, 1, 1, 1};

                /** @brief Records the calls. */
                HostGraphProbe probe;

                /** @brief The operations under test. */
                SpatialOps ops{probe.recorder()};
        };

        TEST_F(Small_SpatialConvolution, AnotherElementTypeIsRefused)
        {
            const Tensor in = engine->create_tensor({1, 4, 4, 2}, DataType::Float64);
            const Tensor weights = floats({5, 3, 3, 2});
            Tensor out = floats({1, 4, 4, 5});

            expect_refusal([&] { ops.convolution(in, weights, nullptr, out, g); },
                           "spatial.convolution", "in");
        }

        TEST_F(Small_SpatialConvolution, AnOutputOfAnotherElementTypeThanTheImageIsRefused)
        {
            const Tensor in = engine->create_tensor({1, 4, 4, 2}, DataType::Half);
            const Tensor weights = engine->create_tensor({5, 3, 3, 2}, DataType::Half);
            Tensor out = floats({1, 4, 4, 5});

            expect_refusal([&] { ops.convolution(in, weights, nullptr, out, g); },
                           "spatial.convolution", "out");
        }

        TEST_F(Small_SpatialConvolution, ABankOfOtherExtentsIsRefused)
        {
            const Tensor in = floats({1, 4, 4, 2});
            const Tensor weights = floats({5, 3, 3, 4});
            Tensor out = floats({1, 4, 4, 5});

            expect_refusal([&] { ops.convolution(in, weights, nullptr, out, g); },
                           "spatial.convolution", "weights");
        }

        TEST_F(Small_SpatialConvolution, ABiasThatIsNotOneValuePerFilterIsRefused)
        {
            const Tensor in = floats({1, 4, 4, 2});
            const Tensor weights = floats({5, 3, 3, 2});
            const Tensor bias = floats({2});
            Tensor out = floats({1, 4, 4, 5});

            expect_refusal([&] { ops.convolution(in, weights, &bias, out, g); },
                           "spatial.convolution", "bias");
        }

        TEST_F(Small_SpatialConvolution, AnOutputThatIsTheInputIsRefused)
        {
            Tensor in = floats({1, 4, 4, 2});
            const Tensor weights = floats({2, 3, 3, 2});

            expect_refusal([&] { ops.convolution(in, weights, nullptr, in, g); },
                           "spatial.convolution", "out");
        }

        TEST_F(Small_SpatialConvolution, AGradientOfAnotherBatchIsRefused)
        {
            const Tensor dy = floats({2, 4, 4, 5});
            const Tensor weights = floats({5, 3, 3, 2});
            Tensor dx = floats({1, 4, 4, 2});

            expect_refusal([&] { ops.convolution_backward(dy, weights, dx, g); },
                           "spatial.convolution_backward", "dy");
        }

        TEST_F(Small_SpatialConvolution, AFilterGradientOverItsInputIsRefused)
        {
            const Tensor dy = floats({1, 4, 4, 2});
            Tensor in = floats({2, 3, 3, 2});

            expect_refusal(
                [&] { ops.convolution_weights_backward(floats({2, 3, 3, 2}), in, in, g); },
                "spatial.convolution_weights_backward", "dweights");
        }
    } // namespace Test
} // namespace SushiBLAS
