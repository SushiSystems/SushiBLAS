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
 * @brief Times the Hermitian level 3 routines and the complex level 2 routines in both layouts and prints the rate per matrix order.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdio>
#include <vector>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using SushiBLAS::Core::DataType;
    using SushiBLAS::Core::Layout;
    using SushiBLAS::Core::Side;
    using SushiBLAS::Core::Transpose;
    using SushiBLAS::Core::Uplo;

    /// @brief Matrix orders of the level 3 rows when no size is given.
    const std::vector<int64_t> K_LEVEL3_SIZES = {256, 1024};

    /// @brief Matrix orders of the level 2 rows when no size is given.
    const std::vector<int64_t> K_LEVEL2_SIZES = {1024, 4096};

    /// @brief Complex data types timed for every order.
    const std::vector<DataType> K_DTYPES = {DataType::Complex32, DataType::Complex64};

    /// @brief Layouts every order is timed in, each on an engine of its own.
    const std::vector<Layout> K_LAYOUTS = {Layout::ColumnMajor, Layout::RowMajor};

    /// @brief Value written into every element of every vector.
    constexpr double K_VECTOR_VALUE = 1.0;

    /// @brief Scale of the rank updates: zero, so the matrix they rewrite keeps its values.
    constexpr double K_UPDATE_SCALE = 0.0;

    /// @brief Real operations of one complex multiply-add.
    constexpr double K_COMPLEX_FLOPS = 8.0;

    /// @brief Matrix elements per unit of the printed rate of the level 2 rows.
    constexpr double K_ELEMENTS_PER_MEGAELEMENT = 1.0e6;

    /// @brief Returns n as a floating-point factor of an operation count.
    [[nodiscard]] double as_factor(int64_t n) noexcept
    {
        return static_cast<double>(n);
    }

    /// @brief Times HEMM, HERK and HER2K on n x n operands and prints one row each.
    void benchmark_level3(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                          const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "blas_complex", table);
        SushiBLAS::BLASOps blas(timer.recorder());
        SushiBLAS::Tensor a = Bench::create_tensor(engine, {n, n}, dtype);
        SushiBLAS::Tensor b = Bench::create_tensor(engine, {n, n}, dtype);
        SushiBLAS::Tensor c = Bench::create_tensor(engine, {n, n}, dtype);

        // Every element is 1 / n, so the matrix is Hermitian whichever triangle a routine reads.
        const double matrix_value = 1.0 / as_factor(n);
        Bench::fill_tensor(a, matrix_value);
        Bench::fill_tensor(b, matrix_value);

        const double cube = as_factor(n) * as_factor(n) * as_factor(n);
        const double gflop = Bench::K_FLOPS_PER_GIGAFLOP;
        timer.time("hemm", dtype, n, K_COMPLEX_FLOPS * cube, gflop,
                   [&]() { blas.hemm(a, b, c, Side::Left, Uplo::Lower); });
        timer.time("herk", dtype, n, 0.5 * K_COMPLEX_FLOPS * cube, gflop,
                   [&]() { blas.herk(a, c, Uplo::Lower); });
        timer.time("her2k", dtype, n, K_COMPLEX_FLOPS * cube, gflop,
                   [&]() { blas.her2k(a, b, c, Uplo::Lower); });
    }

    /// @brief Times the complex level 2 routines on an n x n matrix and prints one row each.
    void benchmark_level2(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                          const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "blas_complex", table);
        SushiBLAS::BLASOps blas(timer.recorder());
        SushiBLAS::Tensor dense = Bench::create_tensor(engine, {n, n}, dtype);
        SushiBLAS::Tensor x = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor y = Bench::create_tensor(engine, {n}, dtype);
        Bench::fill_tensor(dense, 1.0 / as_factor(n));
        Bench::fill_tensor(x, K_VECTOR_VALUE);
        Bench::fill_tensor(y, K_VECTOR_VALUE);

        const double dense_elements = as_factor(n) * as_factor(n);
        const double triangle_elements = as_factor(SushiBLAS::Dispatch::packed_elements(n));
        const double unit = K_ELEMENTS_PER_MEGAELEMENT;

        timer.time("gemv", dtype, n, dense_elements, unit, [&]() { blas.gemv(dense, x, y); });
        timer.time("gemv T", dtype, n, dense_elements, unit,
                   [&]() { blas.gemv(dense, x, y, Transpose::Trans); });
        timer.time("gemv C", dtype, n, dense_elements, unit,
                   [&]() { blas.gemv(dense, x, y, Transpose::ConjTrans); });
        timer.time("hemv", dtype, n, dense_elements, unit,
                   [&]() { blas.hemv(dense, x, y, Uplo::Upper); });
        timer.time("her", dtype, n, triangle_elements, unit,
                   [&]() { blas.her(y, dense, Uplo::Upper, K_UPDATE_SCALE); });
        timer.time("her2", dtype, n, triangle_elements, unit,
                   [&]() { blas.her2(x, y, dense, Uplo::Upper, K_UPDATE_SCALE); });
    }

    /// @brief Times both levels in every complex data type in one layout.
    void benchmark_layout(SushiRuntime::Runtime& runtime, Layout layout, int argc, char** argv)
    {
        const std::vector<int64_t> level3 = Bench::parse_sizes(argc, argv, K_LEVEL3_SIZES);
        const std::vector<int64_t> level2 = Bench::parse_sizes(argc, argv, K_LEVEL2_SIZES);

        SushiBLAS::Engine engine(runtime, layout);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "blas_complex");

        const Bench::ResultTable products("GFLOP/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "level3"))
                continue;
            for (const int64_t n : level3)
                benchmark_level3(runtime, engine, products, dtype, n);
        }

        const Bench::ResultTable vectors("Melem/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "level2"))
                continue;
            for (const int64_t n : level2)
                benchmark_level2(runtime, engine, vectors, dtype, n);
        }
        std::printf("\n");
    }

    /// @brief Times every routine in each layout.
    void run(int argc, char** argv)
    {
        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        for (const Layout layout : K_LAYOUTS)
            benchmark_layout(runtime, layout, argc, argv);
    }
} // namespace

/// @brief Runs the complex BLAS benchmark; sizes are optional matrix orders for both levels.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
