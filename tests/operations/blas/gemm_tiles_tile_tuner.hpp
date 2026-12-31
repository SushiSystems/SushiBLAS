/**************************************************************************/
/* gemm_tiles_tile_tuner.hpp                                              */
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
 * @file gemm_tiles_tile_tuner.hpp
 * @brief Declares the mode that finds the fastest catalog shape of each size class.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/kernel_work.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmTiles
        {
            /** @brief Times every admitted shape and prints the table entries of both classes. */
            class TileTuner final
            {
                public:
                    /** @brief Tunes FLOAT32, and FLOAT64 where the device has the aspect. */
                    static void run(sycl::queue& q, const Device::Profile& profile)
                    {
                        tune<float>(q, profile, Core::DataType::Float32);
                        if (profile.supports_fp64)
                            tune<double>(q, profile, Core::DataType::Float64);
                    }

                private:
                    /** @brief Holds the orders timed; they span both size classes on most GPUs. */
                    static constexpr std::array<std::int64_t, 6> K_ORDERS = {128,  256,  512,
                                                                             1024, 2048, 4096};

                    /** @brief Holds the number of size classes. */
                    static constexpr std::size_t K_CLASSES = 2;

                    /** @brief Holds a shape's time over the best one, summed over a size class. */
                    struct ClassScore
                    {
                        double sum = 0.0;       /**< Sum of median time over the best median. */
                        int orders = 0;         /**< Orders of the class the shape ran at. */
                        double gigaflops = 0.0; /**< Rate at the last order timed, the largest. */
                    };

                    /** @brief Names the score of each role in one size class. */
                    using ClassScores = std::array<ClassScore, Kernels::K_GEMM_TILE_ROLE_COUNT>;

                    /** @brief Times one role on one square product. */
                    template<typename T>
                    [[nodiscard]] static Bench::Timing time_role(Kernels::GemmTileRole role,
                                                                 sycl::queue& q, std::int64_t n,
                                                                 const T* a, const T* b, T* c)
                    {
                        const Kernels::OperandAccess access = Kernels::operand_access(
                            Core::Layout::ColumnMajor, Core::Transpose::NoTrans, n);
                        return Kernels::visit_gemm_tile<T>(role, [&](auto tile)
                        {
                            using Shape = Kernels::GemmTile<T, decltype(tile)::K_ROLE>;
                            return Bench::time_iterations([&]()
                            {
                                Kernels::SYCL::Detail::gemm_local_tiled<T, Shape>(
                                    q, n, n, n, T(1), a, access, 0, b, access, 0, T(0), c, access,
                                    0, 1, {}, Kernels::GemmIdentityEpilogue{}).wait();
                            });
                        });
                    }

                    /** @brief Times the shapes of one element type and prints its table entries. */
                    template<typename T>
                    static void tune(sycl::queue& q, const Device::Profile& profile,
                                     Core::DataType dtype)
                    {
                        std::array<ClassScores, K_CLASSES> scores{};
                        for (const std::int64_t n : K_ORDERS)
                            time_order<T>(q, profile, dtype, n, scores);

                        std::printf("\n");
                        print_winner(profile, dtype, "Small", scores[0]);
                        print_rates(profile, dtype, "Large", scores[1]);
                        std::printf("\n");
                    }

                    /** @brief Times the admitted shapes at one order and adds to their scores. */
                    template<typename T>
                    static void time_order(sycl::queue& q, const Device::Profile& profile,
                                           Core::DataType dtype, std::int64_t n,
                                           std::array<ClassScores, K_CLASSES>& scores)
                    {
                        const auto shapes = Kernels::gemm_tile_traits<T>();
                        const std::size_t elements = static_cast<std::size_t>(n * n);
                        const Bench::DeviceArray<T> a(q, elements, T(1));
                        const Bench::DeviceArray<T> b(q, elements, T(0.5));
                        const Bench::DeviceArray<T> c(q, elements, T(0));

                        std::array<double, Kernels::K_GEMM_TILE_ROLE_COUNT> seconds{};
                        double best = std::numeric_limits<double>::infinity();
                        for (const Kernels::GemmTileTraits& shape : shapes)
                        {
                            if (!Kernels::admits_gemm_tile(profile, shape))
                                continue;
                            Bench::Timing timing =
                                time_role<T>(shape.role, q, n, a.get(), b.get(), c.get());
                            Bench::state_product_work(timing.ran, GemmShape{n, n, n, 1, dtype, 0});
                            const double median = timing.median_seconds;
                            seconds[static_cast<std::size_t>(shape.role)] = median;
                            best = median < best ? median : best;

                            const double order = static_cast<double>(n);
                            const double flops = 2.0 * order * order * order;
                            const std::string role(Kernels::to_string(shape.role));
                            std::printf("%-6s %-9s %5lld  %10.3f ms  %9.1f GFLOP/s\n",
                                        Bench::dtype_name(dtype), role.c_str(),
                                        static_cast<long long>(n), median * 1.0e3,
                                        flops / median / Bench::K_FLOPS_PER_GIGAFLOP);
                            Bench::record_row(("gemm tile " + role).c_str(), dtype, n, timing,
                                              flops, Bench::K_FLOPS_PER_GIGAFLOP, "GFLOP/s");
                        }

                        const Kernels::GemmSizeClass size_class = Kernels::gemm_size_class(
                            profile, shapes[0], Kernels::GemmTileProduct{n, n, n, 1, dtype});
                        ClassScores& class_scores = scores[static_cast<std::size_t>(size_class)];
                        for (std::size_t role = 0; role < seconds.size(); ++role)
                        {
                            if (seconds[role] <= 0.0)
                                continue;
                            const double order = static_cast<double>(n);
                            class_scores[role].sum += seconds[role] / best;
                            ++class_scores[role].orders;
                            class_scores[role].gigaflops =
                                2.0 * order * order * order / seconds[role] /
                                Bench::K_FLOPS_PER_GIGAFLOP;
                        }
                    }

                    /** @brief Prints the table entry of the best shape of a timed class. */
                    static void print_winner(const Device::Profile& profile, Core::DataType dtype,
                                             const char* size_class, const ClassScores& scores)
                    {
                        int orders = 0;
                        for (const ClassScore& score : scores)
                            orders = score.orders > orders ? score.orders : orders;
                        if (orders == 0)
                            return;

                        // Only a shape that ran at every order of the class can win it.
                        std::size_t winner = scores.size();
                        for (std::size_t role = 0; role < scores.size(); ++role)
                            if (scores[role].orders == orders &&
                                (winner == scores.size() || scores[role].sum < scores[winner].sum))
                                winner = role;

                        print_entry(profile, dtype, size_class, winner, scores[winner]);
                    }

                    /** @brief Prints an entry for every shape of a timed class, with its rate. */
                    static void print_rates(const Device::Profile& profile, Core::DataType dtype,
                                            const char* size_class, const ClassScores& scores)
                    {
                        for (std::size_t role = 0; role < scores.size(); ++role)
                            if (scores[role].orders > 0)
                                print_entry(profile, dtype, size_class, role, scores[role]);
                    }

                    /** @brief Prints one entry as the table spells it. */
                    static void print_entry(const Device::Profile& profile, Core::DataType dtype,
                                            const char* size_class, std::size_t role,
                                            const ClassScore& score)
                    {
                        std::printf("GemmTileEntry{Device::Architecture::%s, Core::DataType::%s, "
                                    "GemmSizeClass::%s, GemmTileRole::%s, %.0f},\n",
                                    Device::to_string(profile.architecture),
                                    data_type_enumerator(dtype), size_class,
                                    Kernels::to_string(Kernels::K_GEMM_TILE_ROLES[role]).data(),
                                    score.gigaflops);
                    }

                    /** @brief Returns the enumerator a table entry spells a tuned dtype with. */
                    [[nodiscard]] static const char* data_type_enumerator(
                        Core::DataType dtype) noexcept
                    {
                        return dtype == Core::DataType::Float64 ? "Float64" : "Float32";
                    }
            };
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
