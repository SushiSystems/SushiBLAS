/**************************************************************************/
/* benchmark_convolution_gradients.cpp                                    */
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
 * @file benchmark_convolution_gradients.cpp
 * @brief Times a convolution and its two gradients beside the im2col and product they replace.
 * @author Mustafa Garip
 * @see tests/operations/spatial/README.md
 */

#include <array>
#include <cstdint>
#include <initializer_list>
#include <string>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;
    using SushiBLAS::Core::Transpose;
    using SushiBLAS::Spatial::ConvGeometry;

    /// @brief Holds the extents of one convolution whose padding keeps `in / stride` cells.
    struct ConvolutionCase
    {
        int64_t side = 0;     ///< Input rows, and columns.
        int64_t channels = 0; ///< Input channels.
        int64_t filters = 0;  ///< Output channels.
        int64_t window = 1;   ///< Window rows, and columns; odd.
        int64_t stride = 1;   ///< Cells between windows on both axes.
    };

    /// @brief The kinds of convolution of a YOLOv8 step at 640 pixels, one row for each extent.
    constexpr std::array<ConvolutionCase, 13> K_CASES = {{{640, 3, 16, 3, 2},
                                                          {320, 16, 32, 3, 2},
                                                          {160, 32, 32, 1, 1},
                                                          {160, 16, 16, 3, 1},
                                                          {160, 32, 64, 3, 2},
                                                          {160, 64, 64, 3, 1},
                                                          {80, 64, 64, 1, 1},
                                                          {80, 32, 32, 3, 1},
                                                          {80, 64, 80, 3, 1},
                                                          {80, 64, 128, 3, 2},
                                                          {40, 64, 64, 3, 1},
                                                          {40, 128, 256, 3, 2},
                                                          {20, 128, 128, 3, 1}}};

    /// @brief Images of a batch when no size is given.
    const std::vector<int64_t> K_DEFAULT_BATCHES = {16};

    /// @brief Value written into every element of every input.
    constexpr double K_VALUE = 0.5;

    /// @brief Returns the window of one case.
    [[nodiscard]] ConvGeometry window_of(const ConvolutionCase& shape) noexcept
    {
        ConvGeometry g;
        g.kernel_h = shape.window;
        g.kernel_w = shape.window;
        g.stride_h = shape.stride;
        g.stride_w = shape.stride;
        g.pad_top = shape.window / 2;
        g.pad_left = shape.window / 2;
        return g;
    }

    /// @brief Returns the row name of one way to compute a case.
    [[nodiscard]] std::string row_label(const char* way, const ConvolutionCase& shape)
    {
        return std::string(way) + " " + std::to_string(shape.side) + "s" +
               std::to_string(shape.stride) + " k" + std::to_string(shape.window) + " " +
               std::to_string(shape.channels) + ">" + std::to_string(shape.filters);
    }

    /// @brief Returns a device tensor of @p dtype filled with K_VALUE.
    [[nodiscard]] SushiBLAS::Tensor filled(SushiBLAS::Engine& engine, DataType dtype,
                                           std::initializer_list<int64_t> dims)
    {
        SushiBLAS::Tensor t = Bench::create_tensor(engine, dims, dtype);
        Bench::fill_tensor(t, K_VALUE);
        return t;
    }

    /// @brief Times the three convolution calls and the forward over a column matrix for one case.
    void benchmark_case(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                        const Bench::ResultTable& table, DataType dtype, int64_t batch,
                        const ConvolutionCase& shape)
    {
        SushiBLAS::RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
        Bench::label_graph(graph, "convolution");
        SushiBLAS::SpatialOps spatial(graph.recorder());
        SushiBLAS::BLASOps blas(graph.recorder());

        const ConvGeometry g = window_of(shape);
        const int64_t out_side = shape.side / shape.stride;
        const int64_t taps = shape.window * shape.window * shape.channels;
        const int64_t windows = batch * out_side * out_side;
        SushiBLAS::Tensor image = filled(engine, dtype, {batch, shape.side, shape.side, shape.channels});
        SushiBLAS::Tensor output = filled(engine, dtype, {batch, out_side, out_side, shape.filters});
        SushiBLAS::Tensor bank =
            filled(engine, dtype, {shape.filters, shape.window, shape.window, shape.channels});
        SushiBLAS::Tensor bank_gradient =
            filled(engine, dtype, {shape.filters, shape.window, shape.window, shape.channels});
        SushiBLAS::Tensor image_gradient =
            filled(engine, dtype, {batch, shape.side, shape.side, shape.channels});
        SushiBLAS::Tensor columns = filled(engine, dtype, {windows, taps});
        SushiBLAS::Tensor flat_bank = filled(engine, dtype, {shape.filters, taps});
        SushiBLAS::Tensor flat_output = filled(engine, dtype, {windows, shape.filters});

        const double flops = 2.0 * static_cast<double>(windows) * static_cast<double>(taps) *
                             static_cast<double>(shape.filters);
        const auto print = [&](const char* way, const Bench::Timing& timing)
        {
            table.print_row(row_label(way, shape).c_str(), dtype, batch, timing, flops,
                            Bench::K_FLOPS_PER_GIGAFLOP);
        };

        print("columns", Bench::measure(graph, [&]()
        {
            spatial.im2col(image, columns, g);
            blas.gemm(columns, flat_bank, flat_output, Transpose::NoTrans, Transpose::Trans);
        }));
        print("conv", Bench::measure(graph, [&]()
        {
            spatial.convolution(image, bank, nullptr, output, g);
        }));
        print("conv dx", Bench::measure(graph, [&]()
        {
            spatial.convolution_backward(output, bank, image_gradient, g);
        }));
        print("conv dw", Bench::measure(graph, [&]()
        {
            spatial.convolution_weights_backward(output, image, bank_gradient, g);
        }));
    }

    /// @brief Times every case at every requested batch.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> batches = Bench::parse_sizes(argc, argv, K_DEFAULT_BATCHES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "convolution");

        const Bench::ResultTable table("GFLOP/s");
        for (const int64_t batch : batches)
            for (const DataType dtype : {DataType::Float32, DataType::Half})
                for (const ConvolutionCase& shape : K_CASES)
                    benchmark_case(runtime, engine, table, dtype, batch, shape);
    }
} // namespace

/// @brief Runs the convolution benchmark; sizes are optional batches.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
