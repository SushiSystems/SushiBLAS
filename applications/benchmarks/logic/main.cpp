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
 * @brief Times the comparisons, where, the logical operators, all and any and prints GB/s per element count.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdio>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/logic/logic.hpp>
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

    /// @brief Value written into every element of the first operand and the condition.
    constexpr double K_FIRST_VALUE = 1.0;

    /// @brief Value written into every element of the second operand.
    constexpr double K_SECOND_VALUE = 0.5;

    /// @brief Times every logic routine at one element count and prints one row each.
    void benchmark_count(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                         const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "logic", table);
        SushiBLAS::LogicOps logic(timer.recorder());
        SushiBLAS::Tensor a = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor b = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor condition = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor out = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor verdict = Bench::create_tensor(engine, {1}, dtype);
        Bench::fill_tensor(a, K_FIRST_VALUE);
        Bench::fill_tensor(b, K_SECOND_VALUE);
        Bench::fill_tensor(condition, K_FIRST_VALUE);

        // Bytes count every operand read and every result written once.
        const double vector_bytes =
            static_cast<double>(n) * static_cast<double>(Bench::dtype_bytes(dtype));
        const double binary = 3.0 * vector_bytes;
        const double unary = 2.0 * vector_bytes;
        const double gb = Bench::K_BYTES_PER_GIGABYTE;

        timer.time("equal", dtype, n, binary, gb, [&]() { logic.equal(a, b, out); });
        timer.time("not_equal", dtype, n, binary, gb, [&]() { logic.not_equal(a, b, out); });
        timer.time("greater", dtype, n, binary, gb, [&]() { logic.greater(a, b, out); });
        timer.time("less", dtype, n, binary, gb, [&]() { logic.less(a, b, out); });
        timer.time("greater_eq", dtype, n, binary, gb, [&]() { logic.greater_equal(a, b, out); });
        timer.time("less_eq", dtype, n, binary, gb, [&]() { logic.less_equal(a, b, out); });
        timer.time("where", dtype, n, 4.0 * vector_bytes, gb,
                   [&]() { logic.where(condition, a, b, out); });
        timer.time("and", dtype, n, binary, gb, [&]() { logic.logical_and(a, b, out); });
        timer.time("or", dtype, n, binary, gb, [&]() { logic.logical_or(a, b, out); });
        timer.time("xor", dtype, n, binary, gb, [&]() { logic.logical_xor(a, b, out); });
        timer.time("not", dtype, n, unary, gb, [&]() { logic.logical_not(a, out); });
        timer.time("all", dtype, n, vector_bytes, gb, [&]() { logic.all(a, verdict); });
        timer.time("any", dtype, n, vector_bytes, gb, [&]() { logic.any(a, verdict); });
    }

    /// @brief Times every data type at every requested element count.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "logic");

        const Bench::ResultTable table("GB/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "logic"))
                continue;
            for (const int64_t n : sizes)
                benchmark_count(runtime, engine, table, dtype, n);
        }
    }
} // namespace

/// @brief Runs the logic benchmark; sizes are optional element counts.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
