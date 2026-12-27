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
 * @brief Times nearest and bilinear upsampling and their backward passes at two scale factors and prints GB/s per image side.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/spatial/spatial.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;

    /// @brief Image sides, H = W, timed when no size is given.
    const std::vector<int64_t> K_DEFAULT_SIZES = {16, 32, 64};

    /// @brief Data types timed for every side.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Scale factors every side is timed at, on both axes.
    const std::vector<int64_t> K_FACTORS = {2, 4};

    /// @brief Images in every batch.
    constexpr int64_t K_BATCH = 8;

    /// @brief Channels of every image.
    constexpr int64_t K_CHANNELS = 64;

    /// @brief Value written into every element of every input.
    constexpr double K_VALUE = 0.5;

    /// @brief Returns the label of a routine at a scale factor, such as "bilinear x4".
    [[nodiscard]] std::string label(const char* routine, int64_t factor)
    {
        return std::string(routine) + " x" + std::to_string(factor);
    }

    /// @brief Times the four routines at one side and one factor and prints one row each.
    void benchmark_factor(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                          const Bench::ResultTable& table, DataType dtype, int64_t side,
                          int64_t factor)
    {
        Bench::RowTimer timer(runtime, engine, "resample", table);
        SushiBLAS::SpatialOps spatial(timer.recorder());
        const int64_t big = side * factor;
        SushiBLAS::Tensor small = Bench::create_tensor(engine, {K_BATCH, side, side, K_CHANNELS}, dtype);
        SushiBLAS::Tensor large = Bench::create_tensor(engine, {K_BATCH, big, big, K_CHANNELS}, dtype);
        SushiBLAS::Tensor grad = Bench::create_tensor(engine, {K_BATCH, side, side, K_CHANNELS}, dtype);
        Bench::fill_tensor(small, K_VALUE);
        Bench::fill_tensor(large, K_VALUE);

        // Each routine reads its input and writes its output once.
        const double element = static_cast<double>(Bench::dtype_bytes(dtype));
        const double small_bytes =
            static_cast<double>(K_BATCH * side * side * K_CHANNELS) * element;
        const double large_bytes = small_bytes * static_cast<double>(factor * factor);
        const double bytes = small_bytes + large_bytes;
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        timer.time(label("ups nearest", factor).c_str(), dtype, side, bytes, gb,
                   [&]() { spatial.upsample_nearest(small, large, factor, factor); });
        timer.time(label("ups nn dx", factor).c_str(), dtype, side, bytes, gb,
                   [&]() { spatial.upsample_nearest_backward(large, grad, factor, factor); });
        timer.time(label("bilinear", factor).c_str(), dtype, side, bytes, gb,
                   [&]() { spatial.upsample_bilinear(small, large, factor, factor); });
        timer.time(label("bilin dx", factor).c_str(), dtype, side, bytes, gb,
                   [&]() { spatial.upsample_bilinear_backward(large, grad, factor, factor); });
    }

    /// @brief Times every data type at every requested side and factor.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "resample");
        std::printf("batch:         %lld images of %lld channels\n\n",
                    static_cast<long long>(K_BATCH), static_cast<long long>(K_CHANNELS));

        const Bench::ResultTable table("GB/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "resample"))
                continue;
            for (const int64_t side : sizes)
                for (const int64_t factor : K_FACTORS)
                    benchmark_factor(runtime, engine, table, dtype, side, factor);
        }
    }
} // namespace

/// @brief Runs the resampling benchmark; sizes are optional image sides.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
