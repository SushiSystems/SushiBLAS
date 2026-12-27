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
 * @brief Times TBSV, TPSV, TBMV and TPMV at the orders and bandwidths where the solve is cut into diagonal blocks and prints Melem/s.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <cstdio>
#include <string>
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
    using SushiBLAS::Core::Diag;
    using SushiBLAS::Core::Layout;
    using SushiBLAS::Core::Transpose;
    using SushiBLAS::Core::Uplo;

    /// @brief Matrix orders timed when no size is given; a solve of one of them is cut into blocks.
    const std::vector<int64_t> K_DEFAULT_SIZES = {2048, 8192};

    /// @brief Off-diagonals of the band routines; a band wider than the diagonal block is cut.
    const std::vector<int64_t> K_BANDS = {512, 2048};

    /// @brief Data types timed for every order.
    const std::vector<DataType> K_DTYPES = {DataType::Float32, DataType::Float64};

    /// @brief Layouts every order is timed in, each on an engine of its own.
    const std::vector<Layout> K_LAYOUTS = {Layout::ColumnMajor, Layout::RowMajor};

    /// @brief Value written into every element of the vector.
    constexpr double K_VECTOR_VALUE = 1.0;

    /// @brief Matrix elements per unit of the printed rate.
    constexpr double K_ELEMENTS_PER_MEGAELEMENT = 1.0e6;

    /// @brief Creates a band tensor of n lines of stored elements, each along the contiguous axis.
    SushiBLAS::Tensor create_band(SushiBLAS::Engine& engine, DataType dtype, int64_t stored,
                                  int64_t n)
    {
        if (engine.layout() == Layout::ColumnMajor)
            return Bench::create_tensor(engine, {stored, n}, dtype);
        return Bench::create_tensor(engine, {n, stored}, dtype);
    }

    /// @brief Returns the label of a routine at a bandwidth, such as "tbsv k512 T".
    [[nodiscard]] std::string band_label(const char* routine, int64_t band, Transpose trans)
    {
        return std::string(routine) + " k" + std::to_string(band) +
               (trans == Transpose::NoTrans ? "" : " T");
    }

    /// @brief Times the packed routines at one order and prints one row each.
    void benchmark_packed(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                          const Bench::ResultTable& table, DataType dtype, int64_t n)
    {
        Bench::RowTimer timer(runtime, engine, "triangular_blocked", table);
        SushiBLAS::BLASOps blas(timer.recorder());
        const int64_t packed_length = SushiBLAS::Dispatch::packed_elements(n);
        SushiBLAS::Tensor packed = Bench::create_tensor(engine, {packed_length}, dtype);
        SushiBLAS::Tensor x = Bench::create_tensor(engine, {n}, dtype);

        // Every matrix element is 1 / n; with a unit diagonal no result leaves the float range.
        Bench::fill_tensor(packed, 1.0 / static_cast<double>(n));
        Bench::fill_tensor(x, K_VECTOR_VALUE);

        const double elements = static_cast<double>(packed_length);
        const double unit = K_ELEMENTS_PER_MEGAELEMENT;
        for (const Transpose trans : {Transpose::NoTrans, Transpose::Trans})
        {
            const char* suffix = trans == Transpose::NoTrans ? "" : " T";
            timer.time((std::string("tpmv") + suffix).c_str(), dtype, n, elements, unit,
                       [&]() { blas.tpmv(packed, x, Uplo::Upper, trans, Diag::Unit); });
            timer.time((std::string("tpsv") + suffix).c_str(), dtype, n, elements, unit,
                       [&]() { blas.tpsv(packed, x, Uplo::Upper, trans, Diag::Unit); });
        }
    }

    /// @brief Times the band routines at one order and one bandwidth and prints one row each.
    void benchmark_band(SushiRuntime::Runtime& runtime, SushiBLAS::Engine& engine,
                        const Bench::ResultTable& table, DataType dtype, int64_t n, int64_t band)
    {
        Bench::RowTimer timer(runtime, engine, "triangular_blocked", table);
        SushiBLAS::BLASOps blas(timer.recorder());
        SushiBLAS::Tensor triangle_band = create_band(engine, dtype, band + 1, n);
        SushiBLAS::Tensor x = Bench::create_tensor(engine, {n}, dtype);
        Bench::fill_tensor(triangle_band, 1.0 / static_cast<double>(n));
        Bench::fill_tensor(x, K_VECTOR_VALUE);

        const double elements = static_cast<double>(n) * static_cast<double>(band + 1);
        const double unit = K_ELEMENTS_PER_MEGAELEMENT;
        for (const Transpose trans : {Transpose::NoTrans, Transpose::Trans})
        {
            timer.time(band_label("tbmv", band, trans).c_str(), dtype, n, elements, unit, [&]()
            {
                blas.tbmv(triangle_band, x, Uplo::Upper, band, trans, Diag::Unit);
            });
            timer.time(band_label("tbsv", band, trans).c_str(), dtype, n, elements, unit, [&]()
            {
                blas.tbsv(triangle_band, x, Uplo::Upper, band, trans, Diag::Unit);
            });
        }
    }

    /// @brief Times every data type at every requested order in one layout.
    void benchmark_layout(SushiRuntime::Runtime& runtime, Layout layout,
                          const std::vector<int64_t>& sizes)
    {
        SushiBLAS::Engine engine(runtime, layout);
        const Bench::DeviceWarmth warmth =
            Bench::start_benchmark(runtime, engine, "triangular_blocked");

        const Bench::ResultTable table("Melem/s");
        for (const DataType dtype : K_DTYPES)
        {
            if (Bench::skip_unsupported(engine, dtype, "triangular"))
                continue;
            for (const int64_t n : sizes)
            {
                benchmark_packed(runtime, engine, table, dtype, n);
                for (const int64_t band : K_BANDS)
                    if (band < n)
                        benchmark_band(runtime, engine, table, dtype, n, band);
            }
        }
        std::printf("\n");
    }

    /// @brief Times every requested order in each layout.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);

        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        for (const Layout layout : K_LAYOUTS)
            benchmark_layout(runtime, layout, sizes);
    }
} // namespace

/// @brief Runs the blocked triangular benchmark; sizes are optional matrix orders.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
