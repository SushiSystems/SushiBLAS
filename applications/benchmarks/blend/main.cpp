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
 * @brief Times the weighted blend of transforms over points and prints GB/s per point count.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/blend/blend.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;

    /// @brief Point counts timed when no size is given: 2^16, 2^20 and 2^22.
    const std::vector<int64_t> K_DEFAULT_SIZES = {int64_t{1} << 16, int64_t{1} << 20,
                                                  int64_t{1} << 22};

    /// @brief Data types timed for every count.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Transforms in the palette every point indexes.
    constexpr int64_t K_TRANSFORMS = 64;

    /// @brief Influences per point.
    constexpr int64_t K_INFLUENCES = 4;

    /// @brief Components of a position and rows of an affine transform.
    constexpr int64_t K_POSITION = 3;

    /// @brief Components of a homogeneous point and rows of a full transform.
    constexpr int64_t K_HOMOGENEOUS = 4;

    /// @brief Value written into every point, transform element and weight.
    constexpr double K_VALUE = 0.25;

    /// @brief Returns the INT32 indices: point p names transforms p, p + 1, ... modulo the palette.
    [[nodiscard]] SushiBLAS::Tensor spread_indices(SushiBLAS::Engine& engine, int64_t points)
    {
        std::vector<int32_t> values;
        values.reserve(static_cast<std::size_t>(points * K_INFLUENCES));
        for (int64_t p = 0; p < points; ++p)
            for (int64_t j = 0; j < K_INFLUENCES; ++j)
                values.push_back(static_cast<int32_t>((p + j) % K_TRANSFORMS));

        SushiBLAS::Tensor indices = Bench::create_tensor(engine, {points, K_INFLUENCES}, DataType::Int32);
        SushiBLAS::IO().from_vector(indices, values);
        return indices;
    }

    /// @brief Times the blend of positions and of homogeneous points at one count.
    void benchmark_count(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                         const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "blend", table);
        SushiBLAS::BlendOps blend(timer.recorder());
        SushiBLAS::Tensor positions = Bench::create_tensor(engine, {n, K_POSITION}, dtype);
        SushiBLAS::Tensor moved_positions = Bench::create_tensor(engine, {n, K_POSITION}, dtype);
        SushiBLAS::Tensor homogeneous = Bench::create_tensor(engine, {n, K_HOMOGENEOUS}, dtype);
        SushiBLAS::Tensor moved_homogeneous = Bench::create_tensor(engine, {n, K_HOMOGENEOUS}, dtype);
        SushiBLAS::Tensor affine =
            Bench::create_tensor(engine, {K_TRANSFORMS, K_POSITION, K_HOMOGENEOUS}, dtype);
        SushiBLAS::Tensor full =
            Bench::create_tensor(engine, {K_TRANSFORMS, K_HOMOGENEOUS, K_HOMOGENEOUS}, dtype);
        SushiBLAS::Tensor weights = Bench::create_tensor(engine, {n, K_INFLUENCES}, dtype);
        const SushiBLAS::Tensor indices = spread_indices(engine, n);
        Bench::fill_tensor(positions, K_VALUE);
        Bench::fill_tensor(homogeneous, K_VALUE);
        Bench::fill_tensor(affine, K_VALUE);
        Bench::fill_tensor(full, K_VALUE);
        Bench::fill_tensor(weights, K_VALUE);

        // Bytes count each point read and written once, and each influence's index and weight.
        const double element = static_cast<double>(Bench::dtype_bytes(dtype));
        const double count = static_cast<double>(n);
        const double index = static_cast<double>(sizeof(int32_t));
        const double influence_bytes = count * static_cast<double>(K_INFLUENCES) * (index + element);
        const double position_bytes = 2.0 * count * static_cast<double>(K_POSITION) * element;
        const double homogeneous_bytes = 2.0 * count * static_cast<double>(K_HOMOGENEOUS) * element;
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        timer.time("blend 3x4", dtype, n, influence_bytes + position_bytes, gb, [&]()
        {
            blend.blend_transforms(positions, affine, indices, weights, moved_positions);
        });
        timer.time("blend 4x4", dtype, n, influence_bytes + homogeneous_bytes, gb, [&]()
        {
            blend.blend_transforms(homogeneous, full, indices, weights, moved_homogeneous);
        });
    }

    /// @brief Times every data type at every requested point count.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "blend");
        std::printf("palette:       %lld transforms, %lld influences per point\n\n",
                    static_cast<long long>(K_TRANSFORMS), static_cast<long long>(K_INFLUENCES));

        const Bench::ResultTable table("GB/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "blend"))
                continue;
            for (const int64_t n : sizes)
                benchmark_count(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the blend benchmark; sizes are optional point counts.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
