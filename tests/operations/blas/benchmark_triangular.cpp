/**************************************************************************/
/* benchmark_triangular.cpp                                               */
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
 * @file benchmark_triangular.cpp
 * @brief Times the triangular and symmetric BLAS routines in both layouts, in GFLOP/s per size.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/api/data/buffer_storage.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/trsm.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/recording_graph/recording_graph.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/kernel_work.hpp>
#include <SushiBLAS/benchmark_harness/launch_limit.hpp>
#include <SushiBLAS/benchmark_harness/steady_clock.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    namespace Kernels = SushiBLAS::Kernels;
    using SushiBLAS::Core::DataType;
    using SushiBLAS::Core::Diag;
    using SushiBLAS::Core::Layout;
    using SushiBLAS::Core::Side;
    using SushiBLAS::Core::Transpose;
    using SushiBLAS::Core::Uplo;
    using SushiBLAS::ExecutionMode;

    /// @brief Matrix orders timed on a CPU device when no size is given; a CPU runs the large solves slowly.
    const std::vector<int64_t> K_CPU_SIZES = {32, 128, 512};

    /// @brief Matrix orders timed on a GPU device when no size is given.
    const std::vector<int64_t> K_GPU_SIZES = {64, 512, 4096};

    /// @brief Data types timed for every size.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Diagonal block widths the direct TRSV rows time below the matrix order.
    const std::vector<int64_t> K_BLOCK_WIDTHS = {32, 64, 128, 256, 512, 1024};

    /// @brief Order of the smallest launch timed to estimate a b=n row.
    constexpr int64_t K_FIRST_PROBE_ORDER = 512;

    /// @brief Layouts every size is timed in, each on an engine of its own.
    const std::vector<Layout> K_LAYOUTS = {Layout::ColumnMajor, Layout::RowMajor};

    /// @brief Right-hand-side columns of the narrow TRSM rows.
    constexpr int64_t K_NARROW_COLUMNS = 8;

    /// @brief Value written into every element of G, the full operand of GEMM, SYRK and SYR2K.
    constexpr double K_G_VALUE = 1.0;

    /// @brief Value written into every element of H, the second operand of SYR2K.
    constexpr double K_H_VALUE = 0.5;

    /// @brief Value written into every element of B and of x.
    constexpr double K_ONE = 1.0;

    /// @brief Sets a recorder's execution mode and restores the earlier one on destruction.
    class ModeScope final
    {
        public:
            /// @brief Keeps the recorder's mode and sets the given one; the recorder outlives this.
            ModeScope(SushiBLAS::TaskRecorder& recorder, ExecutionMode mode)
                : recorder_(recorder), restored_(recorder.mode())
            {
                recorder_.set_mode(mode);
            }

            /// @brief Restores the mode the recorder had at construction.
            ~ModeScope()
            {
                recorder_.set_mode(restored_);
            }

            ModeScope(const ModeScope&) = delete;
            ModeScope& operator=(const ModeScope&) = delete;
            ModeScope(ModeScope&&) = delete;
            ModeScope& operator=(ModeScope&&) = delete;

        private:
            /// @brief The recorder whose mode is set.
            SushiBLAS::TaskRecorder& recorder_;

            /// @brief The mode the recorder had at construction.
            ExecutionMode restored_;
    };

    /// @brief Returns n as a floating-point factor of a flop count.
    [[nodiscard]] double as_factor(int64_t n) noexcept
    {
        return static_cast<double>(n);
    }

    /// @brief Writes a lower triangle of 1.0 / n under a diagonal of ones into an n x n tensor.
    template<typename T>
    void fill_unit_lower_as(SushiBLAS::Engine& engine, SushiBLAS::Tensor& tensor, int64_t n)
    {
        const std::size_t order = static_cast<std::size_t>(n);
        const T below = static_cast<T>(1.0 / static_cast<double>(n));
        const bool by_columns = engine.layout() == Layout::ColumnMajor;
        std::vector<T> values(order * order, T(0));
        for (std::size_t col = 0; col < order; ++col)
        {
            values[col * order + col] = T(1);
            for (std::size_t row = col + 1; row < order; ++row)
                values[by_columns ? col * order + row : row * order + col] = below;
        }
        SushiBLAS::IO().from_vector(tensor, values);
    }

    /**
     * @brief Returns an n x n lower-triangular tensor with ones on the diagonal and 1.0 / n below.
     * @throws std::invalid_argument for a dtype that is neither FLOAT32 nor FLOAT64.
     */
    [[nodiscard]] SushiBLAS::Tensor unit_lower(SushiBLAS::Engine& engine, DataType dtype, int64_t n)
    {
        SushiBLAS::Tensor tensor = Bench::create_tensor(engine, {n, n}, dtype);
        switch (dtype)
        {
            case DataType::Float32:
                fill_unit_lower_as<float>(engine, tensor, n);
                return tensor;
            case DataType::Float64:
                fill_unit_lower_as<double>(engine, tensor, n);
                return tensor;
            default:
                throw std::invalid_argument("benchmark dtype is neither FLOAT32 nor FLOAT64");
        }
    }

    /// @brief Returns a rows x cols tensor holding one value in every element.
    [[nodiscard]] SushiBLAS::Tensor constant_matrix(SushiBLAS::Engine& engine, DataType dtype,
                                                    int64_t rows, int64_t cols, double value)
    {
        SushiBLAS::Tensor tensor = Bench::create_tensor(engine, {rows, cols}, dtype);
        Bench::fill_tensor(tensor, value);
        return tensor;
    }

    /// @brief Returns a vector of n ones.
    [[nodiscard]] SushiBLAS::Tensor ones_vector(SushiBLAS::Engine& engine, DataType dtype,
                                                int64_t n)
    {
        SushiBLAS::Tensor tensor = Bench::create_tensor(engine, {n}, dtype);
        Bench::fill_tensor(tensor, K_ONE);
        return tensor;
    }

    /// @brief Times the four matrix products on n x n operands and prints one row each.
    void benchmark_products(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                            const Bench::ResultTable& table, DataType dtype, int64_t n,
                            const SushiBLAS::Tensor& a)
    {
        SushiBLAS::RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
        Bench::label_graph(graph, "triangular");
        SushiBLAS::TaskRecorder& recorder = graph.recorder();
        const SushiBLAS::Tensor g = constant_matrix(engine, dtype, n, n, K_G_VALUE);
        const SushiBLAS::Tensor h = constant_matrix(engine, dtype, n, n, K_H_VALUE);
        const SushiBLAS::Tensor b = constant_matrix(engine, dtype, n, n, K_ONE);
        SushiBLAS::Tensor c = Bench::create_tensor(engine, {n, n}, dtype);
        const double cube = as_factor(n) * as_factor(n) * as_factor(n);

        if (table.wants("gemm"))
        {
            const Bench::Timing gemm =
                Bench::measure(graph, [&]() { SushiBLAS::BLASOps(recorder).gemm(g, b, c); });
            table.print_row("gemm", dtype, n, gemm, 2.0 * cube, Bench::K_FLOPS_PER_GIGAFLOP);
        }

        if (table.wants("symm"))
        {
            const Bench::Timing symm = Bench::measure(graph, [&]()
            {
                SushiBLAS::BLASOps(recorder).symm(a, b, c, Side::Left, Uplo::Lower);
            });
            table.print_row("symm", dtype, n, symm, 2.0 * cube, Bench::K_FLOPS_PER_GIGAFLOP);
        }

        if (table.wants("syrk"))
        {
            const Bench::Timing syrk = Bench::measure(graph, [&]()
            {
                SushiBLAS::BLASOps(recorder).syrk(g, c, Uplo::Lower);
            });
            table.print_row("syrk", dtype, n, syrk, cube, Bench::K_FLOPS_PER_GIGAFLOP);
        }

        if (table.wants("syr2k"))
        {
            const Bench::Timing syr2k = Bench::measure(graph, [&]()
            {
                SushiBLAS::BLASOps(recorder).syr2k(g, h, c, Uplo::Lower);
            });
            table.print_row("syr2k", dtype, n, syr2k, 2.0 * cube, Bench::K_FLOPS_PER_GIGAFLOP);
        }
    }

    /// @brief Times TRMV on a vector of ones under one execution mode and prints one row.
    void benchmark_trmv(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                        const Bench::ResultTable& table, DataType dtype, int64_t n,
                        const SushiBLAS::Tensor& a, ExecutionMode mode, const char* label)
    {
        if (!table.wants(label))
            return;
        if (mode == ExecutionMode::ForceReference &&
            a.storage->residency() == SushiRuntime::Residency::Device)
            return;

        SushiBLAS::RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
        Bench::label_graph(graph, "triangular");
        SushiBLAS::TaskRecorder& recorder = graph.recorder();
        SushiBLAS::Tensor x = ones_vector(engine, dtype, n);
        const ModeScope scope(recorder, mode);
        const Bench::Timing timing = Bench::measure(graph, [&]()
        {
            SushiBLAS::BLASOps(recorder).trmv(a, x, Uplo::Lower);
        });
        table.print_row(label, dtype, n, timing, as_factor(n) * as_factor(n),
                        Bench::K_FLOPS_PER_GIGAFLOP);
    }

    /// @brief Times TRSV on a vector of ones under one execution mode and prints one row.
    void benchmark_trsv(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                        const Bench::ResultTable& table, DataType dtype, int64_t n,
                        const SushiBLAS::Tensor& a, ExecutionMode mode, const char* label)
    {
        if (!table.wants(label))
            return;
        if (mode == ExecutionMode::ForceReference &&
            a.storage->residency() == SushiRuntime::Residency::Device)
            return;

        SushiBLAS::RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
        Bench::label_graph(graph, "triangular");
        SushiBLAS::TaskRecorder& recorder = graph.recorder();
        SushiBLAS::Tensor x = ones_vector(engine, dtype, n);
        const ModeScope scope(recorder, mode);
        const Bench::Timing timing = Bench::measure(graph, [&]()
        {
            SushiBLAS::BLASOps(recorder).trsv(a, x, Uplo::Lower);
        });
        table.print_row(label, dtype, n, timing, as_factor(n) * as_factor(n),
                        Bench::K_FLOPS_PER_GIGAFLOP);
    }

    /// @brief Times TRSM from the left on n x columns right-hand sides of ones and prints one row.
    void benchmark_trsm(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                        const Bench::ResultTable& table, DataType dtype, int64_t n,
                        const SushiBLAS::Tensor& a, int64_t columns, const char* label)
    {
        if (!table.wants(label))
            return;

        SushiBLAS::RecordingGraph graph(runtime, engine.scratch_pool(), engine.mode());
        Bench::label_graph(graph, "triangular");
        SushiBLAS::TaskRecorder& recorder = graph.recorder();
        SushiBLAS::Tensor b = constant_matrix(engine, dtype, n, columns, K_ONE);
        const Bench::Timing timing = Bench::measure(graph, [&]()
        {
            SushiBLAS::BLASOps(recorder).trsm(a, b, Side::Left, Uplo::Lower);
        });
        table.print_row(label, dtype, n, timing, as_factor(n) * as_factor(n) * as_factor(columns),
                        Bench::K_FLOPS_PER_GIGAFLOP);
    }

    /**
     * @brief Launches the SYCL TRSM kernel on the leading order x columns system and waits;
     *        a device error of the launch is raised here.
     * @tparam T Element type of the arrays.
     * @param block Steps of one diagonal block; the kernel clamps it to [1, order].
     */
    template<typename T>
    void launch_solve(sycl::queue& queue, Layout layout, const T* a, int64_t lda, T* b,
                      int64_t ldb, int64_t order, int64_t columns, int64_t block)
    {
        const Kernels::SYCL::TriangularSolvePlan plan{block};
        // FLOAT32 and FLOAT64 accumulate in their own type, so the kernel reads no workspace.
        Kernels::SYCL::trsm<T>(queue, plan, layout, Side::Left, Uplo::Lower, Transpose::NoTrans,
                               Diag::NonUnit, order, columns, T(1), a, lda, 0, b, ldb, 0, 1,
                               nullptr, {}).wait_and_throw();
    }

    /**
     * @brief Times the SYCL TRSM kernel under one block width, called on the tensors' pointers.
     * @tparam T Element type of a's dtype.
     * @param block Steps of one diagonal block; the kernel clamps it to [1, n].
     * @pre No graph holds a recorded task that touches a.
     */
    template<typename T>
    void benchmark_solve_kernel(sycl::queue& queue, SushiBLAS::Engine& engine,
                            const Bench::ResultTable& table, int64_t n,
                            const SushiBLAS::Tensor& a, int64_t columns, int64_t block,
                            const std::string& label)
    {
        if (!table.wants(label))
            return;

        SushiBLAS::Tensor b = constant_matrix(engine, a.dtype, n, columns, K_ONE);
        const T* const pa = a.data_as<T>();
        T* const pb = b.data_as<T>();
        const int64_t ldb = engine.layout() == Layout::ColumnMajor ? n : columns;

        Bench::Timing timing = Bench::time_iterations([&]()
        {
            launch_solve<T>(queue, engine.layout(), pa, n, pb, ldb, n, columns, block);
        });
        const double side_bytes = as_factor(n) * as_factor(columns) * sizeof(T);
        Bench::state_kernel_work(timing.ran, "blas.lvl3.trsm",
                                 SushiBLAS::TriangleShape{n, columns, 1, a.dtype},
                                 as_factor(SushiBLAS::Dispatch::packed_elements(n)) * sizeof(T) +
                                     side_bytes,
                                 side_bytes);
        table.print_row(label.c_str(), a.dtype, n, timing,
                        as_factor(n) * as_factor(n) * as_factor(columns),
                        Bench::K_FLOPS_PER_GIGAFLOP);
    }

    /**
     * @brief Estimates the seconds of the single-block solve of order n, when over the limit.
     * @tparam T Element type of a's dtype.
     * @param columns Right-hand sides of the row; a square row stays square at smaller orders.
     */
    template<typename T>
    [[nodiscard]] std::optional<double> estimate_unblocked_solve(
        sycl::queue& queue, SushiBLAS::Engine& engine, const Bench::LaunchLimit& limit, int64_t n,
        const SushiBLAS::Tensor& a, int64_t columns)
    {
        SushiBLAS::Tensor b = constant_matrix(engine, a.dtype, n, columns, K_ONE);
        const int64_t ldb = engine.layout() == Layout::ColumnMajor ? n : columns;
        const auto columns_at = [&](int64_t order) { return columns == n ? order : columns; };
        const auto seconds_at = [&](int64_t order)
        {
            const Bench::SteadyClock now;
            const double start = now();
            launch_solve<T>(queue, engine.layout(), a.data_as<T>(), n, b.data_as<T>(), ldb, order,
                            columns_at(order), order);
            return now() - start;
        };
        const auto work_at = [&](int64_t order)
        {
            return as_factor(order) * as_factor(order) * as_factor(columns_at(order));
        };
        return limit.estimate_over(K_FIRST_PROBE_ORDER, n, seconds_at, work_at);
    }

    /// @brief Times the kernel as one block of order n, or skips a row estimated over the limit.
    template<typename T>
    void benchmark_unblocked_solve(sycl::queue& queue, SushiBLAS::Engine& engine,
                                   const Bench::ResultTable& table,
                                   const Bench::LaunchLimit& limit, int64_t n,
                                   const SushiBLAS::Tensor& a, int64_t columns, const char* label)
    {
        if (!table.wants(label))
            return;

        const std::optional<double> estimate =
            estimate_unblocked_solve<T>(queue, engine, limit, n, a, columns);
        if (!estimate)
        {
            benchmark_solve_kernel<T>(queue, engine, table, n, a, columns, n, label);
            return;
        }
        char reason[128];
        std::snprintf(reason, sizeof(reason),
                      "order %lld: one launch is estimated at %.2f s, over --max-launch-ms=%.0f",
                      static_cast<long long>(n), *estimate, limit.seconds() * 1.0e3);
        Bench::skip_rows(label, a.dtype, reason);
    }

    /// @brief Times the SYCL TRSM kernel at every block width for one element type.
    template<typename T>
    void benchmark_solve_kernels_as(sycl::queue& queue, SushiBLAS::Engine& engine,
                                const Bench::ResultTable& table,
                                const Bench::LaunchLimit& limit, int64_t n,
                                const SushiBLAS::Tensor& a)
    {
        // A width of n or more is the single block the b=n row times.
        for (const int64_t block : K_BLOCK_WIDTHS)
        {
            if (block < n)
                benchmark_solve_kernel<T>(queue, engine, table, n, a, 1, block,
                                      "trsv b=" + std::to_string(block));
        }
        benchmark_unblocked_solve<T>(queue, engine, table, limit, n, a, 1, "trsv b=n");
        benchmark_unblocked_solve<T>(queue, engine, table, limit, n, a, K_NARROW_COLUMNS,
                                     "trsm b=n r=8");
        benchmark_unblocked_solve<T>(queue, engine, table, limit, n, a, n, "trsm b=n r=n");
    }

    /**
     * @brief Times the SYCL TRSM kernel at every block width for the dtype of a.
     * @throws std::invalid_argument for a dtype that is neither FLOAT32 nor FLOAT64.
     */
    void benchmark_solve_kernels(sycl::queue& queue, SushiBLAS::Engine& engine,
                             const Bench::ResultTable& table, const Bench::LaunchLimit& limit,
                             int64_t n, const SushiBLAS::Tensor& a)
    {
        switch (a.dtype)
        {
            case DataType::Float32:
                benchmark_solve_kernels_as<float>(queue, engine, table, limit, n, a);
                return;
            case DataType::Float64:
                benchmark_solve_kernels_as<double>(queue, engine, table, limit, n, a);
                return;
            default:
                throw std::invalid_argument("benchmark dtype is neither FLOAT32 nor FLOAT64");
        }
    }

    /// @brief Times every row of the program for one data type and one order.
    void benchmark_size(SushiRuntime::Runtime& runtime, sycl::queue& queue,
                        SushiBLAS::Engine& engine, const Bench::ResultTable& table,
                        const Bench::LaunchLimit& limit, DataType dtype, int64_t n)
    {
        const SushiBLAS::Tensor a = unit_lower(engine, dtype, n);

        benchmark_products(runtime, engine, table, dtype, n, a);
        benchmark_trmv(runtime, engine, table, dtype, n, a, ExecutionMode::ForceSYCL, "trmv");
        benchmark_trmv(runtime, engine, table, dtype, n, a, ExecutionMode::ForceReference,
                       "trmv ref");
        benchmark_trsv(runtime, engine, table, dtype, n, a, ExecutionMode::ForceSYCL, "trsv");
        benchmark_trsv(runtime, engine, table, dtype, n, a, ExecutionMode::ForceReference,
                       "trsv ref");
        benchmark_trsm(runtime, engine, table, dtype, n, a, K_NARROW_COLUMNS, "trsm r=8");
        benchmark_trsm(runtime, engine, table, dtype, n, a, n, "trsm r=n");
        benchmark_solve_kernels(queue, engine, table, limit, n, a);
    }

    /// @brief Times every data type at every requested size in one layout.
    void benchmark_layout(SushiRuntime::Runtime& runtime, Layout layout,
                          const std::vector<int64_t>& sizes, const Bench::RowFilter& filter,
                          const Bench::LaunchLimit& limit)
    {
        SushiBLAS::Engine engine(runtime, layout);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "triangular");

        sycl::queue& queue = runtime.advanced().queue(SushiRuntime::DeviceIndex{0});
        const Bench::ResultTable table("GFLOP/s", filter);
        for (const DataType dtype : K_DTYPES)
        {
            for (const int64_t n : sizes)
                benchmark_size(runtime, queue, engine, table, limit, dtype, n);
        }
        std::printf("\n");
    }

    /// @brief Times every requested size in each layout.
    void run(int argc, char** argv)
    {
        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        const bool gpu = runtime.advanced().queue(SushiRuntime::DeviceIndex{0}).get_device().is_gpu();
        const Bench::RowFilter filter = Bench::take_row_filter(argc, argv);
        const Bench::LaunchLimit limit =
            Bench::take_launch_limit(argc, argv, gpu ? Bench::K_GPU_LAUNCH_SECONDS : 0.0);
        const std::vector<int64_t> sizes =
            Bench::parse_sizes(argc, argv, gpu ? K_GPU_SIZES : K_CPU_SIZES);

        for (const Layout layout : K_LAYOUTS)
            benchmark_layout(runtime, layout, sizes, filter, limit);
    }
} // namespace

/// @brief Runs the triangular benchmark: matrix orders, `--only=<text>` and `--max-launch-ms=<ms>`, all optional.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
