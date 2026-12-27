/**************************************************************************/
/* main.cpp                                                               */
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
 * @file main.cpp
 * @brief Times an im2col and the GEMM that follows it as one convolution at the YOLOv4 forward geometries and prints GFLOP/s.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdio>
#include <string>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

#include "operations/blas/yolov4_gemm_shapes.hpp"

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;
    using SushiBLAS::Core::Layout;
    using SushiBLAS::Core::Transpose;
    using SushiBLAS::Spatial::ConvGeometry;
    using SushiBLAS::Test::YoloShape;

    /// @brief Images in the batch of the YOLOv4 step the shapes come from.
    constexpr int64_t K_BATCH = 2;

    /// @brief Side of the convolution window, padded by one so the output keeps the input's side.
    constexpr int64_t K_WINDOW = 3;

    /// @brief Value written into every input and weight element.
    constexpr double K_VALUE = 0.5;

    /// @brief Holds the extents of the convolution that lowers to one forward product.
    struct Convolution
    {
        int64_t side = 0;     ///< Image height and width.
        int64_t channels = 0; ///< Input channels.
        int64_t filters = 0;  ///< Output channels.
    };

    /**
     * @brief Returns the convolution a forward product of the YOLOv4 table lowers from.
     * @return The extents; zero sides when the product is no 3 x 3 convolution of square images.
     */
    [[nodiscard]] Convolution convolution_of(const YoloShape& product) noexcept
    {
        Convolution convolution;
        if (product.m % K_BATCH != 0 || product.k % (K_WINDOW * K_WINDOW) != 0)
            return convolution;

        const int64_t pixels = product.m / K_BATCH;
        int64_t side = 1;
        while (side * side < pixels)
            ++side;
        if (side * side != pixels)
            return convolution;

        convolution.side = side;
        convolution.channels = product.k / (K_WINDOW * K_WINDOW);
        convolution.filters = product.n;
        return convolution;
    }

    /// @brief Returns a 3 x 3 window with a stride of one and one zero on every side.
    [[nodiscard]] ConvGeometry same_window() noexcept
    {
        ConvGeometry g;
        g.kernel_h = K_WINDOW;
        g.kernel_w = K_WINDOW;
        g.pad_top = 1;
        g.pad_left = 1;
        return g;
    }

    /// @brief Times im2col and the product with the filters as one recording and prints one row.
    void benchmark_convolution(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                               const Bench::ResultTable& table, const YoloShape& product,
                               const Convolution& convolution)
    {
        Bench::RowTimer timer(runtime, engine, "convolution", table);
        SushiBLAS::SpatialOps spatial(timer.recorder());
        SushiBLAS::BLASOps blas(timer.recorder());
        const DataType dtype = DataType::Float32;
        const int64_t side = convolution.side;
        SushiBLAS::Tensor image =
            Bench::create_tensor(engine, {K_BATCH, side, side, convolution.channels}, dtype);
        SushiBLAS::Tensor cols = Bench::create_tensor(engine, {product.m, product.k}, dtype);
        SushiBLAS::Tensor filters = Bench::create_tensor(engine, {product.n, product.k}, dtype);
        SushiBLAS::Tensor out = Bench::create_tensor(engine, {product.m, product.n}, dtype);
        Bench::fill_tensor(image, K_VALUE);
        Bench::fill_tensor(filters, K_VALUE);

        const ConvGeometry window = same_window();

        // The rate counts the product's operations; the gather's bytes are inside the time.
        const double flops = 2.0 * static_cast<double>(product.m) *
                             static_cast<double>(product.n) * static_cast<double>(product.k);
        const std::string label = std::string("conv ") + product.role + " " +
                                  std::to_string(product.m) + "x" + std::to_string(product.n) +
                                  "x" + std::to_string(product.k);
        timer.time(label.c_str(), dtype, product.k, flops, Bench::K_FLOPS_PER_GIGAFLOP, [&]()
        {
            spatial.im2col(image, cols, window);
            blas.gemm(cols, filters, out, Transpose::NoTrans, Transpose::Trans);
        });
    }

    /// @brief Times every forward product of the YOLOv4 table that lowers from a 3 x 3 convolution.
    void run(int, char**)
    {
        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime, Layout::RowMajor);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "convolution");
        std::printf("batch:         %lld images, a %lld x %lld window padded by one\n\n",
                    static_cast<long long>(K_BATCH), static_cast<long long>(K_WINDOW),
                    static_cast<long long>(K_WINDOW));

        const Bench::ResultTable table("GFLOP/s");
        for (const YoloShape& product : SushiBLAS::Test::K_YOLOV4_SHAPES)
        {
            if (std::string(product.role) != "F")
                continue;

            const Convolution convolution = convolution_of(product);
            if (convolution.side == 0)
                continue;
            benchmark_convolution(runtime, engine, table, product, convolution);
        }
    }
} // namespace

/// @brief Runs the convolution benchmark; it takes no arguments.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
