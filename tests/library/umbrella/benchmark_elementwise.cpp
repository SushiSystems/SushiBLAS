/**************************************************************************/
/* benchmark_elementwise.cpp                                              */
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
 * @file benchmark_elementwise.cpp
 * @brief Times add, in-place exp and in-place relu and prints GB/s per element count.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>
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

    /// @brief Value written into every element of the first operand.
    constexpr double K_A_VALUE = -0.25;

    /// @brief Value written into every element of the second operand.
    constexpr double K_B_VALUE = 0.75;

    /// @brief Times the three element-wise operations at one count and prints one row each.
    void benchmark_count(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                         const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        SushiBLAS::RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
        Bench::label_graph(graph, "elementwise");
        SushiBLAS::TaskRecorder& recorder = graph.recorder();
        SushiBLAS::Tensor a = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor b = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor c = Bench::create_tensor(engine, {n}, dtype);
        Bench::fill_tensor(a, K_A_VALUE);
        Bench::fill_tensor(b, K_B_VALUE);

        const double tensor_bytes =
            static_cast<double>(n) * static_cast<double>(Bench::dtype_bytes(dtype));
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        // add reads two tensors and writes one; exp and relu read and write the same tensor.
        table.print_row("add", dtype, n,
                        Bench::measure(graph,
                                       [&]() { SushiBLAS::ElementwiseOps(recorder).add(a, b, c); }),
                        3.0 * tensor_bytes, gb);
        table.print_row("exp", dtype, n,
                        Bench::measure(graph,
                                       [&]() { SushiBLAS::ElementwiseOps(recorder).exp(c); }),
                        2.0 * tensor_bytes, gb);
        table.print_row("relu", dtype, n,
                        Bench::measure(graph, [&]() { SushiBLAS::NonLinearOps(recorder).relu(a); }),
                        2.0 * tensor_bytes, gb);
    }

    /// @brief Times every data type at every requested count.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "elementwise");

        const Bench::ResultTable table("GB/s");
        for (const DataType dtype : K_DTYPES)
        {
            for (const int64_t n : sizes)
                benchmark_count(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the element-wise benchmark; sizes are optional element counts.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
