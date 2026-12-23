/**************************************************************************/
/* gemm_tiles_timed_product.hpp                                           */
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
 * @file gemm_tiles_timed_product.hpp
 * @brief Declares a FLOAT32 product on the device and the row a benchmark mode prints for it.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

#include "operations/blas/yolov4_gemm_shapes.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmTiles
        {
            /** @brief Holds one dense RowMajor product and its operands on the device. */
            struct TimedProduct final
            {
                /**
                 * @brief Allocates A, B and C of a product.
                 * @pre queue and profile outlive the product.
                 */
                TimedProduct(sycl::queue& queue, const Device::Profile& profile,
                             const YoloShape& shape)
                    : queue(queue),
                      profile(profile),
                      shape(shape),
                      lda(Core::is_transposed(shape.trans_a) ? shape.m : shape.k),
                      ldb(Core::is_transposed(shape.trans_b) ? shape.k : shape.n),
                      a_access(Kernels::operand_access(Core::Layout::RowMajor, shape.trans_a, lda)),
                      b_access(Kernels::operand_access(Core::Layout::RowMajor, shape.trans_b, ldb)),
                      c_access(Kernels::operand_access(Core::Layout::RowMajor,
                                                       Core::Transpose::NoTrans, shape.n)),
                      a(queue, static_cast<std::size_t>(shape.m * shape.k), 1.0F),
                      b(queue, static_cast<std::size_t>(shape.k * shape.n), 0.5F),
                      c(queue, static_cast<std::size_t>(shape.m * shape.n), 0.0F)
                {

                }

                sycl::queue& queue;               /**< The queue every launch is submitted to. */
                const Device::Profile& profile;   /**< The device of the queue. */
                YoloShape shape;                  /**< The role, the transposes and the extents. */
                std::int64_t lda;                 /**< Lead dimension of A. */
                std::int64_t ldb;                 /**< Lead dimension of B. */
                Kernels::OperandAccess a_access;  /**< How op(A) is read. */
                Kernels::OperandAccess b_access;  /**< How op(B) is read. */
                Kernels::OperandAccess c_access;  /**< How C is written. */
                Bench::DeviceArray<float> a;      /**< The stored A. */
                Bench::DeviceArray<float> b;      /**< The stored B. */
                Bench::DeviceArray<float> c;      /**< The stored C. */
            };

            /** @brief Returns whether a device can host the work-group of a tile shape. */
            template<typename Shape>
            [[nodiscard]] bool hosts_shape(const Device::Profile& profile)
            {
                return Device::hosts_local_tile(profile,
                                                {Shape::local_mem_bytes(),
                                                 static_cast<std::size_t>(Shape::K_WG_ITEMS)});
            }

            /** @brief Launches a product on the tiled kernel in one tile shape. */
            template<typename Shape>
            [[nodiscard]] sycl::event launch_tile(const TimedProduct& p)
            {
                return Kernels::SYCL::Detail::gemm_local_tiled<float, Shape>(
                    p.queue, p.shape.m, p.shape.n, p.shape.k, 1.0F, p.a.get(), p.a_access, 0,
                    p.b.get(), p.b_access, 0, 0.0F, p.c.get(), p.c_access, 0, 1, {},
                    Kernels::GemmIdentityEpilogue{});
            }

            /** @brief Prints a role, the extents and a kernel's name, without a newline. */
            inline void print_row_head(const char* role, std::int64_t m, std::int64_t n,
                                       std::int64_t k, const char* name)
            {
                std::printf("%-3s %5lld x %5lld x %6lld  %-24s", role, static_cast<long long>(m),
                            static_cast<long long>(n), static_cast<long long>(k), name);
            }

            /** @brief Ends a row with the median and shortest time and the GFLOP/s. */
            inline void print_row_timing(double flops, const Bench::Timing& timing)
            {
                std::printf("  %10.3f ms  min %10.3f ms  %9.1f GFLOP/s\n",
                            timing.median_seconds * 1.0e3, timing.min_seconds * 1.0e3,
                            flops / timing.median_seconds / Bench::K_FLOPS_PER_GIGAFLOP);
            }

            /** @brief Times a launch of a product and prints its row. */
            template<typename Launch>
            void time_row(const char* name, const YoloShape& shape, Launch launch)
            {
                const double flops = 2.0 * static_cast<double>(shape.m) *
                                     static_cast<double>(shape.n) * static_cast<double>(shape.k);
                print_row_head(shape.role, shape.m, shape.n, shape.k, name);
                print_row_timing(flops, Bench::time_iterations(launch));
            }

            /** @brief Prints the row of a kernel that does not run a product, with the reason. */
            inline void skip_row(const char* name, const YoloShape& shape, const char* reason)
            {
                print_row_head(shape.role, shape.m, shape.n, shape.k, name);
                std::printf("  skipped: %s\n", reason);
            }
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
