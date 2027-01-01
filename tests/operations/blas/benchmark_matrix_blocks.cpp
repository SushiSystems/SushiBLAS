/**************************************************************************/
/* benchmark_matrix_blocks.cpp                                            */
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
 * @file benchmark_matrix_blocks.cpp
 * @brief Times the two blocks of the matrix-unit GEMM against each other in one process, in HALF.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/kernel_work.hpp>

namespace
{
    namespace Bench = SushiBLAS::Bench;
    namespace Device = SushiBLAS::Device;
    namespace Kernels = SushiBLAS::Kernels;
    using Kernels::MatrixPolicyId;
    using Kernels::OperandAccess;
    using SushiBLAS::Core::DataType;
    using SushiBLAS::Core::Layout;

    /// @brief Square matrix orders timed when no size is given.
    const std::vector<int64_t> K_DEFAULT_SIZES = {128, 256, 512, 768, 1024, 1536};

    /// @brief Rounds a row takes; each times both blocks, so a clock change meets both.
    constexpr std::size_t K_ROUNDS = 5;

    /// @brief Holds one square HALF product and how its operands are stored.
    struct SquareProduct
    {
        int64_t order;        ///< Rows, columns and summed extent.
        const sycl::half* a;  ///< The stored A.
        const sycl::half* b;  ///< The stored B.
        sycl::half* c;        ///< The stored C.
        OperandAccess access; ///< How all three are read.
    };

    /// @brief Launches a product on one policy and block, whatever its verified flag says.
    template<typename Block, typename... Policies>
    [[nodiscard]] sycl::event launch_block(sycl::queue& q, MatrixPolicyId policy,
                                           const SquareProduct& p,
                                           Kernels::MatrixPolicyList<Policies...>)
    {
        const Kernels::SYCL::Detail::GemmStore<sycl::half, Kernels::GemmIdentityEpilogue> store(
            sycl::half(1.0F), sycl::half(0.0F), p.access, Kernels::GemmIdentityEpilogue{});
        std::optional<sycl::event> launched;
        const auto try_policy = [&](MatrixPolicyId id, auto launch)
        {
            if (policy == id)
                launched = launch(q, p.order, p.order, p.order, p.a, p.access, 0, p.b, p.access, 0,
                                  p.c, 0, 1, {}, store, Kernels::SYCL::Detail::DepthSlices{});
        };
        (try_policy(Kernels::K_MATRIX_POLICY_ID<Policies>,
                    &Kernels::SYCL::Detail::gemm_matrix_policy_stored<
                        Policies, Block, Kernels::OperandAccess, Kernels::OperandAccess, sycl::half,
                        decltype(store)>),
         ...);
        return launched.value();
    }

    /// @brief Returns the median time of ten launches of one block, in seconds.
    template<typename Block>
    [[nodiscard]] double time_block(sycl::queue& q, MatrixPolicyId policy, const SquareProduct& p)
    {
        return Bench::time_iterations([&]()
        {
            launch_block<Block>(q, policy, p, Kernels::MatrixPolicyCatalog{}).wait();
        }).median_seconds;
    }

    /// @brief Returns the middle of the round times.
    [[nodiscard]] double middle_of(std::array<double, K_ROUNDS> seconds)
    {
        std::sort(seconds.begin(), seconds.end());
        return seconds[K_ROUNDS / 2];
    }

    /// @brief Records the round times of one block as a row of the program's result stream.
    void record_block(const char* operation, int64_t n, const std::array<double, K_ROUNDS>& rounds)
    {
        const double order = static_cast<double>(n);
        Bench::Timing timing{middle_of(rounds), *std::min_element(rounds.begin(), rounds.end())};
        timing.samples.assign(rounds.begin(), rounds.end());
        Bench::state_product_work(timing.ran, SushiBLAS::GemmShape{n, n, n, 1, DataType::Half, 0});
        timing.ran.variants = {Device::KernelVariant::GemmJointMatrix};
        Bench::record_row(operation, DataType::Half, n, timing, 2.0 * order * order * order,
                          Bench::K_FLOPS_PER_GIGAFLOP, "GFLOP/s");
    }

    /// @brief Times both blocks of one order in turn and prints a row, or why none runs.
    void time_order(SushiBLAS::Engine& engine, sycl::queue& q, const Device::Profile& profile,
                    int64_t n)
    {
        const bool row_major = engine.layout() == Layout::RowMajor;
        const char* layout = Bench::layout_name(engine.layout());
        SushiBLAS::Tensor a = Bench::create_tensor(engine, {n, n}, DataType::Half);
        SushiBLAS::Tensor b = Bench::create_tensor(engine, {n, n}, DataType::Half);
        SushiBLAS::Tensor c = Bench::create_tensor(engine, {n, n}, DataType::Half);
        Bench::fill_tensor(a, 1.0);
        Bench::fill_tensor(b, 0.5);
        const SquareProduct product{n, a.data_as<sycl::half>(), b.data_as<sycl::half>(),
                                    c.data_as<sycl::half>(),
                                    row_major ? OperandAccess{n, 1, false}
                                              : OperandAccess{1, n, false}};

        if (!Kernels::SYCL::Detail::joint_matrix_fits(profile, n, n, n, product.a, product.access,
                                                      0, product.b, product.access, 0, 1))
        {
            Bench::skip_rows(("gemm matrix n=" + std::to_string(n)).c_str(), DataType::Half,
                             "no matrix kernel of the library serves the device and the product");
            return;
        }
        const Kernels::MatrixPolicyChoice choice = Kernels::choose_matrix_policy(
            profile, Kernels::SYCL::Detail::matrix_product(
                         n, n, n, product.access, product.access, 1,
                         Kernels::SYCL::Detail::DepthSlices{}));

        std::array<double, K_ROUNDS> large{};
        std::array<double, K_ROUNDS> small{};
        for (std::size_t round = 0; round < K_ROUNDS; ++round)
        {
            large[round] = time_block<Kernels::GemmJointMatrixTile>(q, choice.policy, product);
            small[round] = time_block<Kernels::GemmJointMatrixSmallTile>(q, choice.policy, product);
        }
        record_block("gemm matrix 128x64", n, large);
        record_block("gemm matrix 64x64", n, small);
        const double large_ms = middle_of(large) * 1.0e3;
        const double small_ms = middle_of(small) * 1.0e3;
        const double order = static_cast<double>(n);
        std::printf("%-12s %6lld %12.4f %12.4f %12.3f %12.2f  %s\n", layout,
                    static_cast<long long>(n), large_ms, small_ms, small_ms / large_ms,
                    2.0 * order * order * order / (std::min(large_ms, small_ms) * 1.0e9),
                    choice.small_block ? "64x64" : "128x64");
    }

    /// @brief Prints the device, then one row an order for each layout.
    void run(int argc, char** argv)
    {
        const std::vector<int64_t> sizes = Bench::parse_sizes(argc, argv, K_DEFAULT_SIZES);
        SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
        sycl::queue& q = runtime.advanced().queue(SushiRuntime::DeviceIndex{0});
        const Device::Profile& profile = Device::profile_for(q);

        for (const Layout layout : {Layout::ColumnMajor, Layout::RowMajor})
        {
            SushiBLAS::Engine engine(runtime, layout);
            const Bench::DeviceWarmth warmth =
                Bench::start_benchmark(runtime, engine, "matrix_blocks");
            std::printf("%-12s %6s %12s %12s %12s %12s  %s\n", "layout", "order", "128x64 ms",
                        "64x64 ms", "small/large", "best TFLOP/s", "library runs");
            for (const int64_t n : sizes)
                time_order(engine, q, profile, n);
            std::printf("\n");
        }
    }
} // namespace

/// @brief Runs the comparison; sizes are optional matrix orders, multiples of 8.
int main(int argc, char** argv)
{
    return Bench::run_guarded(run, argc, argv);
}
