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
 * @brief Times the batched FFT, its inverse, the real transforms and the 1-D convolution and prints GFLOP/s per row length.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/experimental/signal/transforms.hpp>
#include <SushiBLAS/signal/signal.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::FftKind;
    using SushiBLAS::FftShape;
    using SushiBLAS::Core::DataType;

    /// @brief Samples per row timed when no size is given.
    const std::vector<int64_t> K_DEFAULT_SIZES = {256, 4096, 65536};

    /// @brief Complex data types the transforms are timed in.
    const std::vector<DataType> K_COMPLEX_DTYPES = {DataType::Complex32, DataType::Complex64};

    /// @brief Real data types the convolution is timed in.
    const std::vector<DataType> K_REAL_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Transforms laid out one after another in every 1-D row.
    constexpr int64_t K_BATCH = 64;

    /// @brief Rows of every 2-D transform.
    constexpr int64_t K_ROWS_2D = 64;

    /// @brief Taps of the convolution; a row shorter than this is not timed.
    constexpr int64_t K_TAPS = 63;

    /// @brief Value written into every input element.
    constexpr double K_INPUT_VALUE = 1.0;

    /// @brief Real floating-point operations per point and octave of a complex FFT.
    constexpr double K_FFT_FLOPS_PER_POINT = 5.0;

    /// @brief Returns the real data type a complex data type pairs with.
    [[nodiscard]] DataType scalar_of(DataType complex_dtype) noexcept
    {
        return complex_dtype == DataType::Complex32 ? DataType::Float32 : DataType::Float64;
    }

    /// @brief Returns the operations of one complex transform of points elements.
    [[nodiscard]] double fft_flops(int64_t points) noexcept
    {
        const double count = static_cast<double>(points);
        return K_FFT_FLOPS_PER_POINT * count * std::log2(count);
    }

    /// @brief Times the transforms at one row length and prints one row each.
    void benchmark_transforms(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                              const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "signal", table);
        SushiBLAS::TransformsOps transforms(timer.recorder());
        const DataType scalar = scalar_of(dtype);
        const int64_t half = n / 2 + 1;
        const int64_t odd = n - 1;
        const std::size_t batch = static_cast<std::size_t>(K_BATCH);
        const std::size_t columns = static_cast<std::size_t>(n);

        SushiBLAS::Tensor samples = Bench::create_tensor(engine, {K_BATCH, n}, dtype);
        SushiBLAS::Tensor spectrum = Bench::create_tensor(engine, {K_BATCH, n}, dtype);
        SushiBLAS::Tensor real_samples = Bench::create_tensor(engine, {K_BATCH, n}, scalar);
        SushiBLAS::Tensor half_spectrum = Bench::create_tensor(engine, {K_BATCH, half}, dtype);
        SushiBLAS::Tensor odd_samples = Bench::create_tensor(engine, {K_BATCH, odd}, dtype);
        SushiBLAS::Tensor odd_spectrum = Bench::create_tensor(engine, {K_BATCH, odd}, dtype);
        SushiBLAS::Tensor plane = Bench::create_tensor(engine, {K_ROWS_2D, n}, dtype);
        SushiBLAS::Tensor plane_spectrum = Bench::create_tensor(engine, {K_ROWS_2D, n}, dtype);
        Bench::fill_tensor(samples, K_INPUT_VALUE);
        Bench::fill_tensor(spectrum, K_INPUT_VALUE);
        Bench::fill_tensor(real_samples, K_INPUT_VALUE);
        Bench::fill_tensor(half_spectrum, K_INPUT_VALUE);
        Bench::fill_tensor(odd_samples, K_INPUT_VALUE);
        Bench::fill_tensor(plane, K_INPUT_VALUE);

        const FftShape complex_rows{1, columns, batch, FftKind::ComplexToComplex};
        const FftShape real_rows{1, columns, batch, FftKind::RealToComplex};
        const FftShape odd_rows{1, static_cast<std::size_t>(odd), batch,
                                FftKind::ComplexToComplex};
        const FftShape plane_shape{static_cast<std::size_t>(K_ROWS_2D), columns, 1,
                                   FftKind::ComplexToComplex};
        const double gflop = Bench::K_FLOPS_PER_GIGAFLOP;
        const double rows_flops = static_cast<double>(K_BATCH) * fft_flops(n);

        timer.time("fft", dtype, n, rows_flops, gflop,
                   [&]() { transforms.fft(samples, spectrum, complex_rows); });
        const SushiBLAS::FftPlan rows_plan(complex_rows, scalar);
        timer.time("fft plan", dtype, n, rows_flops, gflop,
                   [&]() { transforms.fft(samples, spectrum, rows_plan); });
        timer.time("ifft", dtype, n, rows_flops, gflop,
                   [&]() { transforms.inverse_fft(spectrum, samples, complex_rows); });
        timer.time("rfft", dtype, n, 0.5 * rows_flops, gflop,
                   [&]() { transforms.fft(real_samples, half_spectrum, real_rows); });
        timer.time("irfft", dtype, n, 0.5 * rows_flops, gflop,
                   [&]() { transforms.inverse_fft(half_spectrum, real_samples, real_rows); });
        timer.time("fft n-1", dtype, odd,
                   static_cast<double>(K_BATCH) * fft_flops(odd), gflop,
                   [&]() { transforms.fft(odd_samples, odd_spectrum, odd_rows); });
        timer.time("fft 2d", dtype, n, fft_flops(K_ROWS_2D * n), gflop,
                   [&]() { transforms.fft(plane, plane_spectrum, plane_shape); });
    }

    /// @brief Times the convolution of K_BATCH rows of n samples with K_TAPS taps.
    void benchmark_convolution(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                               const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        if (n < K_TAPS)
            return;

        Bench::RowTimer timer(runtime, engine, "signal", table);
        SushiBLAS::SignalOps signal(timer.recorder());
        const int64_t valid = n - K_TAPS + 1;
        SushiBLAS::Tensor samples = Bench::create_tensor(engine, {K_BATCH, n}, dtype);
        SushiBLAS::Tensor taps = Bench::create_tensor(engine, {K_TAPS}, dtype);
        SushiBLAS::Tensor out = Bench::create_tensor(engine, {K_BATCH, valid}, dtype);
        Bench::fill_tensor(samples, K_INPUT_VALUE);
        Bench::fill_tensor(taps, K_INPUT_VALUE);

        const double flops =
            2.0 * static_cast<double>(K_BATCH) * static_cast<double>(valid) * K_TAPS;
        timer.time("conv1d", dtype, n, flops, Bench::K_FLOPS_PER_GIGAFLOP,
                   [&]() { signal.convolve_1d(samples, taps, out); });
    }

    /// @brief Times every transform and the convolution at every requested row length.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "signal");
        std::printf("batch:         %lld rows per 1-D transform, %lld rows per 2-D plane\n\n",
                    static_cast<long long>(K_BATCH), static_cast<long long>(K_ROWS_2D));

        const Bench::ResultTable table("GFLOP/s");
        for (const DataType dtype : K_COMPLEX_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "fft"))
                continue;
            for (const int64_t n : sizes)
                benchmark_transforms(runtime, engine, table, dtype, n);
        }
        for (const DataType dtype : K_REAL_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "conv1d"))
                continue;
            for (const int64_t n : sizes)
                benchmark_convolution(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the signal benchmark; sizes are optional samples per row.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
