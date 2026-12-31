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
 * @brief Times every reduction that benchmark_reductions leaves out, whole-tensor and along an axis, and prints GB/s per element count.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstdint>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;

    /// @brief Element counts timed when no size is given: 2^16, 2^20 and 2^24.
    const std::vector<int64_t> K_DEFAULT_SIZES = {int64_t{1} << 16, int64_t{1} << 20,
                                                  int64_t{1} << 24};

    /// @brief Data types timed for every count.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Columns of the matrix the along-axis reductions run on; its rows are n over this.
    constexpr int64_t K_COLUMNS = 256;

    /// @brief Columns of the narrow matrix, fewer than the lanes of a sub-group.
    constexpr int64_t K_FEW_COLUMNS = 8;

    /// @brief Images of the batch mean_spatial runs on.
    constexpr int64_t K_SAMPLES = 8;

    /// @brief Channels of every image; its pixels are the count over K_SAMPLES and this.
    constexpr int64_t K_CHANNELS = 64;

    /// @brief Entries per row top_k_mask_along marks.
    constexpr int64_t K_TOP = 8;

    /// @brief Value written into every input element; a product of them stays finite.
    constexpr double K_INPUT_VALUE = 1.0;

    /// @brief Times the whole-tensor reductions at one element count and prints one row each.
    void benchmark_whole(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                         const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "reductions_all", table);
        SushiBLAS::ReductionOps reductions(timer.recorder());
        SushiBLAS::Tensor input = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor result = Bench::create_tensor(engine, {1}, dtype);
        SushiBLAS::Tensor index = Bench::create_tensor(engine, {1}, DataType::Int64);
        Bench::fill_tensor(input, K_INPUT_VALUE);

        // Bytes count the input read once; the one-element result is ignored.
        const double bytes =
            static_cast<double>(n) * static_cast<double>(Bench::dtype_bytes(dtype));
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        timer.time("mean", dtype, n, bytes, gb, [&]() { reductions.mean(input, result); });
        timer.time("min", dtype, n, bytes, gb, [&]() { reductions.min(input, result); });
        timer.time("std", dtype, n, bytes, gb, [&]() { reductions.std(input, result); });
        timer.time("prod", dtype, n, bytes, gb, [&]() { reductions.prod(input, result); });
        timer.time("logsumexp", dtype, n, bytes, gb,
                   [&]() { reductions.logsumexp(input, result); });
        timer.time("asum", dtype, n, bytes, gb, [&]() { reductions.asum(input, result); });
        timer.time("nrm2", dtype, n, bytes, gb, [&]() { reductions.nrm2(input, result); });
        timer.time("argmax", dtype, n, bytes, gb, [&]() { reductions.argmax(input, index); });
        timer.time("argmin", dtype, n, bytes, gb, [&]() { reductions.argmin(input, index); });
        timer.time("nonfinite", dtype, n, bytes, gb,
                   [&]() { reductions.count_nonfinite(input, index); });
    }

    /// @brief Times the reductions along an axis of a matrix of about n elements.
    void benchmark_axes(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                        const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "reductions_all", table);
        SushiBLAS::ReductionOps reductions(timer.recorder());
        const int64_t rows = std::max<int64_t>(1, n / K_COLUMNS);
        const int64_t elements = rows * K_COLUMNS;
        SushiBLAS::Tensor matrix = Bench::create_tensor(engine, {rows, K_COLUMNS}, dtype);
        SushiBLAS::Tensor mask = Bench::create_tensor(engine, {rows, K_COLUMNS}, dtype);
        SushiBLAS::Tensor per_column = Bench::create_tensor(engine, {K_COLUMNS}, dtype);
        SushiBLAS::Tensor per_row = Bench::create_tensor(engine, {rows}, dtype);
        SushiBLAS::Tensor column_index = Bench::create_tensor(engine, {K_COLUMNS}, DataType::Int64);
        SushiBLAS::Tensor row_index = Bench::create_tensor(engine, {rows}, DataType::Int64);
        Bench::fill_tensor(matrix, K_INPUT_VALUE);

        const double bytes =
            static_cast<double>(elements) * static_cast<double>(Bench::dtype_bytes(dtype));
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        timer.time("sum ax0", dtype, elements, bytes, gb,
                   [&]() { reductions.sum_along(matrix, 0, per_column); });
        timer.time("sum ax1", dtype, elements, bytes, gb,
                   [&]() { reductions.sum_along(matrix, 1, per_row); });
        timer.time("max ax0", dtype, elements, bytes, gb,
                   [&]() { reductions.max_along(matrix, 0, per_column); });
        timer.time("max ax1", dtype, elements, bytes, gb,
                   [&]() { reductions.max_along(matrix, 1, per_row); });
        timer.time("min ax0", dtype, elements, bytes, gb,
                   [&]() { reductions.min_along(matrix, 0, per_column); });
        timer.time("min ax1", dtype, elements, bytes, gb,
                   [&]() { reductions.min_along(matrix, 1, per_row); });
        timer.time("argmax ax0", dtype, elements, bytes, gb,
                   [&]() { reductions.argmax_along(matrix, 0, column_index); });
        timer.time("argmax ax1", dtype, elements, bytes, gb,
                   [&]() { reductions.argmax_along(matrix, 1, row_index); });
        timer.time("top_k", dtype, elements, 2.0 * bytes, gb,
                   [&]() { reductions.top_k_mask_along(matrix, K_TOP, mask); });
    }

    /// @brief Times the sum down each column of a matrix of K_FEW_COLUMNS columns.
    void benchmark_few_columns(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                               const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "reductions_all", table);
        SushiBLAS::ReductionOps reductions(timer.recorder());
        const int64_t rows = std::max<int64_t>(1, n / K_FEW_COLUMNS);
        const int64_t elements = rows * K_FEW_COLUMNS;
        SushiBLAS::Tensor matrix = Bench::create_tensor(engine, {rows, K_FEW_COLUMNS}, dtype);
        SushiBLAS::Tensor per_column = Bench::create_tensor(engine, {K_FEW_COLUMNS}, dtype);
        Bench::fill_tensor(matrix, K_INPUT_VALUE);

        const double bytes =
            static_cast<double>(elements) * static_cast<double>(Bench::dtype_bytes(dtype));
        timer.time("sum ax0 few", dtype, elements, bytes, Bench::K_BYTES_PER_GIGABYTE,
                   [&]() { reductions.sum_along(matrix, 0, per_column); });
    }

    /// @brief Times the per-channel mean over the pixels of K_SAMPLES images of about n elements.
    void benchmark_spatial(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                           const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "reductions_all", table);
        SushiBLAS::ReductionOps reductions(timer.recorder());
        const int64_t pixels = std::max<int64_t>(1, n / (K_SAMPLES * K_CHANNELS));
        const int64_t elements = K_SAMPLES * pixels * K_CHANNELS;
        SushiBLAS::Tensor image = Bench::create_tensor(engine, {K_SAMPLES, pixels, 1, K_CHANNELS}, dtype);
        SushiBLAS::Tensor per_channel = Bench::create_tensor(engine, {K_SAMPLES, K_CHANNELS}, dtype);
        Bench::fill_tensor(image, K_INPUT_VALUE);

        const double bytes =
            static_cast<double>(elements) * static_cast<double>(Bench::dtype_bytes(dtype));
        timer.time("mean_spat", dtype, elements, bytes, Bench::K_BYTES_PER_GIGABYTE,
                   [&]() { reductions.mean_spatial(image, per_channel); });
    }

    /// @brief Times every data type at every requested count.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth =
            Bench::start_benchmark(runtime, engine, "reductions_all");

        const Bench::ResultTable table("GB/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "reduce"))
                continue;
            for (const int64_t n : sizes)
            {
                benchmark_whole(runtime, engine, table, dtype, n);
                benchmark_axes(runtime, engine, table, dtype, n);
                benchmark_few_columns(runtime, engine, table, dtype, n);
                benchmark_spatial(runtime, engine, table, dtype, n);
            }
        }
    }
} // namespace

/// @brief Runs the remaining reductions benchmark; sizes are optional element counts.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
