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
 * @brief Times the constant, Xavier and He initialisers and prints Melem/s per vector length.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/rng_stream.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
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

    /// @brief Seed every draw starts from.
    constexpr uint64_t K_SEED = 42;

    /// @brief Inputs per unit of the layer the initialisers are scaled for.
    constexpr int64_t K_FAN_IN = 256;

    /// @brief Outputs per unit of the layer the initialisers are scaled for.
    constexpr int64_t K_FAN_OUT = 512;

    /// @brief Value constant writes.
    constexpr double K_CONSTANT = 0.5;

    /// @brief Elements per unit of the printed rate.
    constexpr double K_ELEMENTS_PER_MEGAELEMENT = 1.0e6;

    /// @brief Times every initialiser on one vector length and prints one row each.
    void benchmark_length(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                          const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "random_fills", table);
        SushiBLAS::RandomOps random(timer.recorder(), engine.rng());
        random.set_seed(K_SEED);
        SushiBLAS::Tensor t = Bench::create_tensor(engine, {n}, dtype);
        const double elements = static_cast<double>(n);
        const double unit = K_ELEMENTS_PER_MEGAELEMENT;

        timer.time("constant", dtype, n, elements, unit,
                   [&]() { random.constant(t, K_CONSTANT); });
        timer.time("xavier_unif", dtype, n, elements, unit,
                   [&]() { random.xavier_uniform(t, K_FAN_IN, K_FAN_OUT); });
        timer.time("xavier_norm", dtype, n, elements, unit,
                   [&]() { random.xavier_normal(t, K_FAN_IN, K_FAN_OUT); });
        timer.time("he_uniform", dtype, n, elements, unit,
                   [&]() { random.he_uniform(t, K_FAN_IN); });
        timer.time("he_normal", dtype, n, elements, unit,
                   [&]() { random.he_normal(t, K_FAN_IN); });
    }

    /// @brief Times every data type at every requested length.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "random_fills");

        const Bench::ResultTable table("Melem/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "fills"))
                continue;
            for (const int64_t n : sizes)
                benchmark_length(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the initialiser benchmark; sizes are optional vector lengths.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
