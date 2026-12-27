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
 * @brief Times the sparse vector gather, gather-and-zero, scatter and rotation and prints GB/s per dense length.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse_storage/sparse_builder.hpp>
#include <SushiBLAS/sparse_storage/sparse_vector.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::SparseOps;
    using SushiBLAS::Core::DataType;

    /// @brief Dense lengths timed when no size is given: 2^16, 2^20 and 2^24.
    const std::vector<int64_t> K_DEFAULT_SIZES = {int64_t{1} << 16, int64_t{1} << 20,
                                                  int64_t{1} << 24};

    /// @brief One stored position of the sparse vector per this many dense positions.
    constexpr int64_t K_VECTOR_SPACING = 16;

    /// @brief Value written into every element of the dense vector.
    constexpr double K_DENSE_VALUE = 1.0;

    /// @brief Cosine of the plane rotation roti applies; it and K_SINE keep the pair's norm.
    constexpr double K_COSINE = 0.6;

    /// @brief Sine of the plane rotation roti applies.
    constexpr double K_SINE = 0.8;

    /// @brief Times the four routines on one dense length and prints one row each.
    template<typename T>
    void benchmark_length(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                          const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "sparse_vector", table);
        SparseOps sparse(timer.recorder());
        const SushiBLAS::SparseBuilder builder(engine.tensor_factory(), SushiRuntime::Residency::Device);
        std::vector<int32_t> positions;
        positions.reserve(static_cast<std::size_t>((n + K_VECTOR_SPACING - 1) / K_VECTOR_SPACING));
        for (int64_t p = 0; p < n; p += K_VECTOR_SPACING)
            positions.push_back(static_cast<int32_t>(p));
        SushiBLAS::SparseVector sx =
            builder.vector_from_entries(n, positions, std::vector<T>(positions.size(), T(1)));
        SushiBLAS::Tensor y = Bench::create_tensor(engine, {n}, dtype);
        Bench::fill_tensor(y, K_DENSE_VALUE);

        // Bytes count each stored entry's index and each dense element it reads or writes, once.
        const double element = static_cast<double>(Bench::dtype_bytes(dtype));
        const double index = static_cast<double>(sizeof(int32_t));
        const double stored = static_cast<double>(sx.nnz());
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        timer.time("gthr", dtype, n, stored * (index + 2.0 * element), gb,
                   [&]() { sparse.gthr(y, sx); });
        timer.time("gthrz", dtype, n, stored * (index + 3.0 * element), gb,
                   [&]() { sparse.gthrz(y, sx); });
        timer.time("sctr", dtype, n, stored * (index + 2.0 * element), gb,
                   [&]() { sparse.sctr(sx, y); });
        timer.time("roti", dtype, n, stored * (index + 4.0 * element), gb,
                   [&]() { sparse.roti(sx, y, K_COSINE, K_SINE); });
    }

    /// @brief Times FLOAT32 and FLOAT64 at every requested dense length.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "sparse_vector");

        const Bench::ResultTable table("GB/s");
        for (const int64_t n : sizes)
            benchmark_length<float>(runtime, engine, table, DataType::Float32, n);
        if (Bench::skip_unsupported(engine, DataType::Float64, "sparse_vec"))
            return;
        for (const int64_t n : sizes)
            benchmark_length<double>(runtime, engine, table, DataType::Float64, n);
    }
} // namespace

/// @brief Runs the sparse vector benchmark; sizes are optional dense lengths.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
