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
 * @brief Times the activation functions and their backward passes and prints GB/s per element count.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>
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

    /// @brief Value written into every element of every operand.
    constexpr double K_VALUE = 0.5;

    /// @brief Times every activation and its backward pass at one count and prints one row each.
    void benchmark_count(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                         const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "nonlinear", table);
        SushiBLAS::NonLinearOps act(timer.recorder());
        SushiBLAS::Tensor t = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor dy = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor x = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor dx = Bench::create_tensor(engine, {n}, dtype);
        Bench::fill_tensor(t, K_VALUE);
        Bench::fill_tensor(dy, K_VALUE);
        Bench::fill_tensor(x, K_VALUE);

        // A forward pass reads and writes one tensor; a backward pass reads two and writes one.
        const double vector_bytes =
            static_cast<double>(n) * static_cast<double>(Bench::dtype_bytes(dtype));
        const double forward = 2.0 * vector_bytes;
        const double backward = 3.0 * vector_bytes;
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        timer.time("relu", dtype, n, forward, gb, [&]() { act.relu(t); });
        timer.time("relu dx", dtype, n, backward, gb, [&]() { act.relu_backward(dy, x, dx); });
        timer.time("leaky_relu", dtype, n, forward, gb, [&]() { act.leaky_relu(t); });
        timer.time("leaky dx", dtype, n, backward,
                   gb, [&]() { act.leaky_relu_backward(dy, x, dx); });
        timer.time("sigmoid", dtype, n, forward, gb, [&]() { act.sigmoid(t); });
        timer.time("sigmoid dx", dtype, n, backward, gb,
                   [&]() { act.sigmoid_backward(dy, x, dx); });
        timer.time("tanh", dtype, n, forward, gb, [&]() { act.tanh(t); });
        timer.time("tanh dx", dtype, n, backward, gb, [&]() { act.tanh_backward(dy, x, dx); });
        timer.time("elu", dtype, n, forward, gb, [&]() { act.elu(t); });
        timer.time("elu dx", dtype, n, backward, gb, [&]() { act.elu_backward(dy, x, dx); });
        timer.time("silu", dtype, n, forward, gb, [&]() { act.silu(t); });
        timer.time("silu dx", dtype, n, backward, gb, [&]() { act.silu_backward(dy, x, dx); });
        timer.time("mish", dtype, n, forward, gb, [&]() { act.mish(t); });
        timer.time("mish dx", dtype, n, backward, gb, [&]() { act.mish_backward(dy, x, dx); });
        timer.time("gelu", dtype, n, forward, gb, [&]() { act.gelu(t); });
        timer.time("gelu dx", dtype, n, backward, gb, [&]() { act.gelu_backward(dy, x, dx); });
        timer.time("gelu_erf", dtype, n, forward, gb, [&]() { act.gelu_erf(t); });
        timer.time("gelu_erf dx", dtype, n, backward, gb,
                   [&]() { act.gelu_erf_backward(dy, x, dx); });
        timer.time("softplus", dtype, n, forward, gb, [&]() { act.softplus(t); });
        timer.time("softplus dx", dtype, n, backward, gb,
                   [&]() { act.softplus_backward(dy, x, dx); });
    }

    /// @brief Times every data type at every requested element count.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "nonlinear");

        const Bench::ResultTable table("GB/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "nonlinear"))
                continue;
            for (const int64_t n : sizes)
                benchmark_count(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the nonlinear benchmark; sizes are optional element counts.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
