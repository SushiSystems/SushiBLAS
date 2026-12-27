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
 * @brief Times the batched LU factorisation, its solve, GMRES and the orthonormalisation sweep and prints the rate per matrix order.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/experimental/lapack/linalg.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/orthonormal/orthonormal_sweep.hpp>
#include <SushiBLAS/random/random.hpp>
#include <SushiBLAS/random_kernels/sycl/orthonormalize.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    namespace Kernels = SushiBLAS::Kernels;
    using SushiBLAS::Core::DataType;

    /// @brief Matrix orders timed when no size is given.
    const std::vector<int64_t> K_DEFAULT_SIZES = {64, 256, 1024};

    /// @brief Data types timed for every order.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Matrices factored and solved in one LU call.
    constexpr int64_t K_BATCH = 8;

    /// @brief Right-hand-side columns of every LU solve.
    constexpr int64_t K_RIGHT_HAND_SIDES = 16;

    /// @brief Relative residual at which GMRES stops; one a FLOAT32 solve reaches.
    constexpr double K_TOLERANCE = 1.0e-4;

    /// @brief Value written into every element of a right-hand side.
    constexpr double K_RIGHT_HAND_SIDE_VALUE = 1.0;

    /// @brief Elements per unit of the printed rate of GMRES and the sweep.
    constexpr double K_ELEMENTS_PER_MEGAELEMENT = 1.0e6;

    /// @brief Fraction of the cubic term of the operations of one LU factorisation.
    constexpr double K_LU_FLOPS_FACTOR = 2.0 / 3.0;

    /// @brief Diagonal of the LU matrices; it dominates the 1 / n of every other element.
    constexpr double K_LU_DIAGONAL = 2.0;

    /// @brief Smallest diagonal element of the GMRES matrices; the largest is this plus K_SPREAD.
    constexpr double K_GMRES_DIAGONAL = 1.0;

    /// @brief Width of the diagonal's spread, which gives the GMRES matrix distinct eigenvalues.
    constexpr double K_SPREAD = 8.0;

    /// @brief Returns n as a floating-point factor of an operation count.
    [[nodiscard]] double as_factor(int64_t n) noexcept
    {
        return static_cast<double>(n);
    }

    /// @brief Writes batch row-major matrices of 1 / n off the diagonal into a tensor.
    template<typename T>
    void upload_matrices(SushiBLAS::Tensor& tensor, int64_t n, int64_t batch, double diagonal,
                         double spread)
    {
        const std::size_t order = static_cast<std::size_t>(n);
        std::vector<T> values(static_cast<std::size_t>(batch) * order * order,
                              static_cast<T>(1.0 / as_factor(n)));
        for (std::size_t matrix = 0; matrix < static_cast<std::size_t>(batch); ++matrix)
            for (std::size_t i = 0; i < order; ++i)
                values[matrix * order * order + i * order + i] = static_cast<T>(
                    diagonal + spread * static_cast<double>(i) / as_factor(n));
        SushiBLAS::IO().from_vector(tensor, values);
    }

    /**
     * @brief Writes batch matrices of the dtype into a tensor.
     * @throws std::invalid_argument for a dtype that is neither FLOAT32 nor FLOAT64.
     */
    void upload_dominant(SushiBLAS::Tensor& tensor, int64_t n, int64_t batch, double diagonal,
                         double spread)
    {
        if (tensor.dtype == DataType::Float32)
            upload_matrices<float>(tensor, n, batch, diagonal, spread);
        else if (tensor.dtype == DataType::Float64)
            upload_matrices<double>(tensor, n, batch, diagonal, spread);
        else
            throw std::invalid_argument("benchmark dtype is neither FLOAT32 nor FLOAT64");
    }

    /// @brief Times the factorisation and the solve of K_BATCH matrices of order n.
    void benchmark_lu(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                      const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "linalg", table);
        SushiBLAS::LinalgOps linalg(timer.recorder());
        const std::size_t order = static_cast<std::size_t>(n);
        const std::size_t batch = static_cast<std::size_t>(K_BATCH);
        const std::size_t rhs_count = static_cast<std::size_t>(K_RIGHT_HAND_SIDES);

        SushiBLAS::Tensor matrices = Bench::create_tensor(engine, {K_BATCH, n, n}, dtype);
        SushiBLAS::Tensor pivots = Bench::create_tensor(engine, {K_BATCH, n}, DataType::UInt32);
        SushiBLAS::Tensor singular = Bench::create_tensor(engine, {K_BATCH}, DataType::UInt32);
        SushiBLAS::Tensor rhs = Bench::create_tensor(engine, {K_BATCH, n, K_RIGHT_HAND_SIDES}, dtype);
        upload_dominant(matrices, n, K_BATCH, K_LU_DIAGONAL, 0.0);
        Bench::fill_tensor(rhs, K_RIGHT_HAND_SIDE_VALUE);

        // A factored matrix is refactored in place; its dominant diagonal keeps every pivot.
        const double gflop = Bench::K_FLOPS_PER_GIGAFLOP;
        const double cube = as_factor(n) * as_factor(n) * as_factor(n);
        timer.time("lu_factor", dtype, n, as_factor(K_BATCH) * K_LU_FLOPS_FACTOR * cube, gflop,
                   [&]() { linalg.lu_factor(matrices, pivots, singular, order, batch); });

        timer.prepare([&]() { linalg.lu_factor(matrices, pivots, singular, order, batch); });
        const double solve_flops = as_factor(K_BATCH) * 2.0 * as_factor(n) * as_factor(n) *
                                   as_factor(K_RIGHT_HAND_SIDES);
        timer.time("lu_solve", dtype, n, solve_flops, gflop, [&]()
        {
            linalg.lu_solve(matrices, pivots, rhs, order, rhs_count, batch);
        });
    }

    /// @brief Times one restarted GMRES solve from a zero guess on a matrix of order n.
    void benchmark_gmres(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                         const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "linalg", table);
        SushiBLAS::LinalgOps linalg(timer.recorder());
        SushiBLAS::RandomOps fill(timer.recorder(), engine.rng());
        SushiBLAS::Tensor matrix = Bench::create_tensor(engine, {n, n}, dtype);
        SushiBLAS::Tensor rhs = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor solution = Bench::create_tensor(engine, {n}, dtype);
        SushiBLAS::Tensor iterations = Bench::create_tensor(engine, {1}, DataType::UInt32);
        SushiBLAS::Tensor residual = Bench::create_tensor(engine, {1}, dtype);
        upload_dominant(matrix, n, 1, K_GMRES_DIAGONAL, K_SPREAD);
        Bench::fill_tensor(rhs, K_RIGHT_HAND_SIDE_VALUE);

        SushiBLAS::GmresOptions options;
        options.relative_tolerance = K_TOLERANCE;

        // The guess is zeroed in the same graph, so every iteration solves from the same start.
        timer.time("gmres", dtype, n, as_factor(n) * as_factor(n), K_ELEMENTS_PER_MEGAELEMENT,
                   [&]()
                   {
                       fill.constant(solution, 0.0);
                       linalg.gmres(matrix, rhs, solution, iterations, residual, options);
                   });
    }

    /// @brief Fills a tensor with a fixed, non-degenerate pattern of values of type T.
    template<typename T>
    void upload_pattern(SushiBLAS::Tensor& tensor)
    {
        constexpr double K_PHASE_STEP = 12.9898;
        constexpr double K_PHASE_OFFSET = 78.233;
        std::vector<T> values(static_cast<std::size_t>(tensor.num_elements));
        for (std::size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<T>(
                std::sin(static_cast<double>(i) * K_PHASE_STEP + K_PHASE_OFFSET));
        SushiBLAS::IO().from_vector(tensor, values);
    }

    /// @brief Times the sweep that orthonormalises the n rows of an n x n matrix, on its pointer.
    template<typename T>
    void benchmark_sweep(sycl::queue& queue, SushiBLAS::Engine& engine,
                         const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        SushiBLAS::Tensor vectors = Bench::create_tensor(engine, {n, n}, dtype);
        upload_pattern<T>(vectors);
        Kernels::VectorSet set;
        set.count = n;
        set.length = n;
        set.elem_stride = vectors.strides[1];
        set.vec_stride = vectors.strides[0];
        T* data = static_cast<T*>(vectors.data());

        const Bench::Timing timing = Bench::time_iterations([&]()
        {
            Kernels::SYCL::Random::orthonormalize<T>(queue, {}, data, set, T(1)).wait();
        });
        table.print_row("orthonormal", dtype, n, timing, as_factor(n) * as_factor(n),
                        K_ELEMENTS_PER_MEGAELEMENT);
    }

    /// @brief Times every routine in every data type at every requested order.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "linalg");
        std::printf("batch:         %lld matrices per LU call, %lld right-hand sides per solve\n\n",
                    static_cast<long long>(K_BATCH), static_cast<long long>(K_RIGHT_HAND_SIDES));

        const Bench::ResultTable factorisation("GFLOP/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "lu"))
                continue;
            for (const int64_t n : sizes)
                benchmark_lu(runtime, engine, factorisation, dtype, n);
        }

        sycl::queue& queue = runtime.advanced().queue(SushiRuntime::DeviceIndex{0});
        const Bench::ResultTable elements("Melem/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "gmres"))
                continue;
            for (const int64_t n : sizes)
            {
                benchmark_gmres(runtime, engine, elements, dtype, n);
                if (dtype == DataType::Float32)
                    benchmark_sweep<float>(queue, engine, elements, dtype, n);
                else
                    benchmark_sweep<double>(queue, engine, elements, dtype, n);
            }
        }
    }
} // namespace

/// @brief Runs the linear algebra benchmark; sizes are optional matrix orders.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
