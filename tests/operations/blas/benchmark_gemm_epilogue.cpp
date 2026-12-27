/**************************************************************************/
/* benchmark_gemm_epilogue.cpp                                            */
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
 * @file benchmark_gemm_epilogue.cpp
 * @brief Times the GEMM kernel with an epilogue bare and inside OffsetEpilogue, in turn.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiRuntime/api/data/buffer_storage.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/kernel_work.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>
#include <SushiBLAS/blas/gemm_split.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    using Bench::DeviceArray;

    /// @brief Rows and columns of C, so four million elements pass through the epilogue.
    constexpr int64_t K_ORDER = 2048;

    /// @brief Rounds of the two kernels in turn, so a change of clock meets both.
    constexpr int K_ROUNDS = 5;

    /// @brief Operations BiasReLUEpilogue does on an element: the addition and the comparison.
    constexpr std::uint32_t K_EPILOGUE_FLOPS = 2;

    /// @brief Holds one summed extent and the labels of its two rows.
    struct DepthRow
    {
        int64_t k;          /**< The summed extent. */
        const char* bare;   /**< Label of the row of the bare epilogue. */
        const char* offset; /**< Label of the row of the wrapped epilogue. */
    };

    /// @brief The depths timed; the shallower the product, the more the epilogue weighs in it.
    constexpr DepthRow K_DEPTHS[] = {
        {8, "bare k=8", "offset k=8"},
        {64, "bare k=64", "offset k=64"},
        {K_ORDER, "bare k=2048", "offset k=2048"},
    };

    /** @brief Adds a per-column bias and clamps the sum at zero. */
    struct BiasReLUEpilogue
    {
        const float* bias; /**< One value per column of C. */

        /** @brief Returns the ReLU of value plus the bias of column col. */
        [[nodiscard]] float operator()(float value, int64_t, int64_t col) const noexcept
        {
            const float biased = value + bias[col];
            return biased > 0.0F ? biased : 0.0F;
        }
    };

    /** @brief Prints one row per round for the epilogue bare and one for it wrapped. */
    void time_depth(sycl::queue& queue, const Bench::ResultTable& table, const DepthRow& row)
    {
        using SushiBLAS::Core::Layout;
        using SushiBLAS::Core::Transpose;

        const std::size_t operand = static_cast<std::size_t>(K_ORDER * row.k);
        const DeviceArray<float> a(queue, operand, 1.0F);
        const DeviceArray<float> b(queue, operand, 0.5F);
        const DeviceArray<float> c(queue, static_cast<std::size_t>(K_ORDER * K_ORDER), 0.0F);
        const DeviceArray<float> bias(queue, static_cast<std::size_t>(K_ORDER), 0.25F);

        const BiasReLUEpilogue bare{bias.get()};
        const SushiBLAS::Dispatch::OffsetEpilogue<BiasReLUEpilogue> offset(bare, 0, 0);
        const auto time_with = [&](const char* label, const auto& epilogue)
        {
            Bench::Timing timing = Bench::time_iterations([&]()
            {
                SushiBLAS::Kernels::SYCL::gemm<float>(
                    queue, Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans, K_ORDER,
                    K_ORDER, row.k, 1.0F, a.get(), row.k, 0, b.get(), K_ORDER, 0, 0.0F, c.get(),
                    K_ORDER, 0, 1, {}, epilogue)
                    .wait();
            });
            Bench::state_product_work(
                timing.ran, SushiBLAS::GemmShape{K_ORDER, K_ORDER, row.k, 1,
                                                 SushiBLAS::Core::DataType::Float32,
                                                 K_EPILOGUE_FLOPS});
            const double flops = 2.0 * static_cast<double>(K_ORDER) *
                                 static_cast<double>(K_ORDER) * static_cast<double>(row.k);
            table.print_row(label, SushiBLAS::Core::DataType::Float32, K_ORDER, timing, flops,
                            Bench::K_FLOPS_PER_GIGAFLOP);
        };

        for (int round = 0; round < K_ROUNDS; ++round)
        {
            time_with(row.bare, bare);
            time_with(row.offset, offset);
        }
    }

    /** @brief Prints the environment and times every depth. */
    void run(int, char**)
    {
        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        SushiBLAS::Engine engine(runtime, SushiBLAS::Core::Layout::RowMajor);
        const Bench::DeviceWarmth warmth = Bench::start_benchmark(runtime, engine, "gemm_epilogue");

        sycl::queue& queue = runtime.advanced().queue(SushiRuntime::DeviceIndex{0});
        const Bench::ResultTable table("GFLOP/s");
        for (const DepthRow& row : K_DEPTHS)
            time_depth(queue, table, row);
    }
} // namespace

/** @brief Runs the epilogue benchmark. */
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
