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
 * @brief Times the converting copy between every pair of real types and the ordered weighted sum and prints GB/s per element count.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;

    /// @brief Element counts timed when no size is given: 2^16, 2^20 and 2^24.
    const std::vector<int64_t> K_DEFAULT_SIZES = {int64_t{1} << 16, int64_t{1} << 20,
                                                  int64_t{1} << 24};

    /// @brief Real data types the conversion pairs are drawn from, where the device holds them.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64, DataType::Half};

    /// @brief Data types ordered_sum is timed in.
    const std::vector<DataType> K_SUM_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Inputs of the ordered sums timed, from one to K_MAX_ORDERED_SUM_INPUTS.
    const std::vector<int64_t> K_SUM_INPUTS = {2, 8, 32};

    /// @brief Most input elements all the inputs of one ordered sum hold; a larger sum is not timed.
    constexpr int64_t K_MAX_SUM_ELEMENTS = int64_t{1} << 27;

    /// @brief Value written into every input element.
    constexpr double K_VALUE = 0.5;

    /// @brief Returns the short name of a real data type, such as "f32".
    [[nodiscard]] const char* short_name(DataType dtype) noexcept
    {
        switch (dtype)
        {
            case DataType::Half:
                return "f16";
            case DataType::Float32:
                return "f32";
            default:
                return "f64";
        }
    }

    /// @brief Times the conversion of one source type to every other type at one count.
    void benchmark_conversions(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                               const Bench::ResultTable& table, DataType source, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "convert_sum", table);
        SushiBLAS::ElementwiseOps elementwise(timer.recorder());
        SushiBLAS::Tensor src = Bench::create_tensor(engine, {n}, source);
        Bench::fill_tensor(src, K_VALUE);
        for (const DataType target : K_DTYPES)
        {
            if (target == source || !Bench::device_supports(engine, target))
                continue;

            SushiBLAS::Tensor dst = Bench::create_tensor(engine, {n}, target);
            const std::string op =
                std::string("cvt ") + short_name(source) + ">" + short_name(target);
            const double bytes = static_cast<double>(n) * static_cast<double>(
                                     Bench::dtype_bytes(source) + Bench::dtype_bytes(target));
            timer.time(op.c_str(), source, n, bytes, Bench::K_BYTES_PER_GIGABYTE,
                       [&]() { elementwise.convert(src, dst); });
        }
    }

    /// @brief Times ordered_sum of each count of inputs at one element count.
    void benchmark_sums(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                        const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "convert_sum", table);
        SushiBLAS::ElementwiseOps elementwise(timer.recorder());
        SushiBLAS::Tensor out = Bench::create_tensor(engine, {n}, dtype);
        for (const int64_t count : K_SUM_INPUTS)
        {
            if (count * n > K_MAX_SUM_ELEMENTS)
                continue;

            std::vector<SushiBLAS::Tensor> inputs;
            inputs.reserve(static_cast<std::size_t>(count));
            for (int64_t i = 0; i < count; ++i)
            {
                inputs.push_back(Bench::create_tensor(engine, {n}, dtype));
                Bench::fill_tensor(inputs.back(), K_VALUE);
            }
            const std::vector<double> weights(static_cast<std::size_t>(count), 1.0);

            // Bytes count every input read once and the sum written once.
            const double bytes = static_cast<double>(n) * static_cast<double>(count + 1) *
                                 static_cast<double>(Bench::dtype_bytes(dtype));
            const std::string op = "osum " + std::to_string(count);
            timer.time(op.c_str(), dtype, n, bytes, Bench::K_BYTES_PER_GIGABYTE,
                       [&]() { elementwise.ordered_sum(inputs, weights, out); });
        }
    }

    /// @brief Times every conversion pair and every ordered sum at every requested count.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "convert_sum");

        const Bench::ResultTable table("GB/s");
        for (const DataType source : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, source, "convert"))
                continue;
            for (const int64_t n : sizes)
                benchmark_conversions(runtime, engine, table, source, n);
        }
        for (const DataType dtype : K_SUM_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "osum"))
                continue;
            for (const int64_t n : sizes)
                benchmark_sums(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the convert and ordered-sum benchmark; sizes are optional element counts.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
