/**************************************************************************/
/* benchmark_level1.cpp                                                   */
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
 * @file benchmark_level1.cpp
 * @brief Times nine level 1 routines, axpy to iamax, and prints GB/s per vector length.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;

    /// @brief Vector lengths timed when no size is given: 2^16, 2^20 and 2^24.
    const std::vector<int64_t> K_DEFAULT_SIZES = {int64_t{1} << 16, int64_t{1} << 20,
                                                  int64_t{1} << 24};

    /// @brief Data types timed for every length.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Value written into every element of x.
    constexpr double K_X_VALUE = 1.0;

    /// @brief Value written into every element of y.
    constexpr double K_Y_VALUE = 2.0;

    /// @brief Scale axpy applies to x.
    constexpr double K_ALPHA = 0.5;

    /// @brief Scale scal applies to x: minus one, so repeated iterations keep each magnitude.
    constexpr double K_SCAL_ALPHA = -1.0;

    /// @brief Cosine of the plane rotation rot applies; with K_ROT_SINE it keeps the norm.
    constexpr double K_ROT_COSINE = 0.6;

    /// @brief Sine of the plane rotation rot applies.
    constexpr double K_ROT_SINE = 0.8;

    /// @brief Times the nine level 1 routines at one length and prints one row each.
    void benchmark_length(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                          const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        SushiBLAS::RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
        Bench::label_graph(graph, "level1");
        SushiBLAS::TaskRecorder& recorder = graph.recorder();
        SushiBLAS::Tensor x = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor y = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor scalar = Bench::create_tensor(engine, {1}, dtype);
        SushiBLAS::Tensor index = Bench::create_tensor(engine, {1}, DataType::Int64);
        Bench::fill_tensor(x, K_X_VALUE);
        Bench::fill_tensor(y, K_Y_VALUE);

        const double vector_bytes =
            static_cast<double>(n) * static_cast<double>(Bench::dtype_bytes(dtype));
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        // Bytes count each input element read once and each output element written once.
        table.print_row("axpy", dtype, n,
                        Bench::measure(graph,
                                       [&]() { SushiBLAS::BLASOps(recorder).axpy(K_ALPHA, x, y); }),
                        3.0 * vector_bytes, gb);
        table.print_row("copy", dtype, n,
                        Bench::measure(graph, [&]() { SushiBLAS::BLASOps(recorder).copy(x, y); }),
                        2.0 * vector_bytes, gb);
        table.print_row("scal", dtype, n,
                        Bench::measure(graph,
                                       [&]()
                                       {
                                           SushiBLAS::BLASOps(recorder).scal(K_SCAL_ALPHA, x);
                                       }),
                        2.0 * vector_bytes, gb);
        table.print_row("swap", dtype, n,
                        Bench::measure(graph, [&]() { SushiBLAS::BLASOps(recorder).swap(x, y); }),
                        4.0 * vector_bytes, gb);
        table.print_row("rot", dtype, n,
                        Bench::measure(graph, [&]()
                                       {
                                           SushiBLAS::BLASOps(recorder).rot(x, y, K_ROT_COSINE,
                                                                            K_ROT_SINE);
                                       }),
                        4.0 * vector_bytes, gb);
        table.print_row("dot", dtype, n,
                        Bench::measure(graph,
                                       [&]() { SushiBLAS::BLASOps(recorder).dot(x, y, scalar); }),
                        2.0 * vector_bytes, gb);
        table.print_row("nrm2", dtype, n,
                        Bench::measure(graph,
                                       [&]() { SushiBLAS::BLASOps(recorder).nrm2(x, scalar); }),
                        vector_bytes, gb);
        table.print_row("asum", dtype, n,
                        Bench::measure(graph,
                                       [&]() { SushiBLAS::BLASOps(recorder).asum(x, scalar); }),
                        vector_bytes, gb);
        table.print_row("iamax", dtype, n,
                        Bench::measure(graph,
                                       [&]() { SushiBLAS::BLASOps(recorder).iamax(x, index); }),
                        vector_bytes, gb);
    }

    /// @brief Times every data type at every requested length.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "level1");

        const Bench::ResultTable table("GB/s");
        for (const DataType dtype : K_DTYPES)
        {
            for (const int64_t n : sizes)
                benchmark_length(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the level 1 benchmark; sizes are optional vector lengths.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
