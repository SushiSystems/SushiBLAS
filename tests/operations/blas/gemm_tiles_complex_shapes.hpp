/**************************************************************************/
/* gemm_tiles_complex_shapes.hpp                                          */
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
 * @file gemm_tiles_complex_shapes.hpp
 * @brief Declares the mode that times the COMPLEX32 candidate shapes on a square product.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <cstdio>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_candidates.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

#include "operations/blas/gemm_tiles_timed_product.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmTiles
        {
            /** @brief Times the Large shape and blocks sized in floats on one COMPLEX32 product. */
            class ComplexShapes final
            {
                public:
                    /** @brief Holds the option that selects the mode. */
                    static constexpr const char* K_OPTION = "--complex";

                    /** @brief Times each candidate, one decision apart from the one before it. */
                    static void run(sycl::queue& q, const Device::Profile& profile)
                    {
                        const std::size_t count = static_cast<std::size_t>(K_ORDER * K_ORDER);
                        const Bench::DeviceArray<C32> a(q, count, C32(1.0F, 0.5F));
                        const Bench::DeviceArray<C32> b(q, count, C32(0.5F, -1.0F));
                        const Bench::DeviceArray<C32> c(q, count, C32(0.0F));

                        time_shape<Kernels::GemmTile<C32, Kernels::GemmTileRole::Large>>(
                            "Large", q, profile, a.get(), b.get(), c.get());
                        time_shape<Kernels::GemmLargeWideTile<C32, 8>>(
                            "Large Wide K8", q, profile, a.get(), b.get(), c.get());
                        time_shape<Kernels::GemmLargeWideTile<C32, 16>>(
                            "Large Wide K16", q, profile, a.get(), b.get(), c.get());
                        std::printf("\n");
                    }

                private:
                    /** @brief Names the element type. */
                    using C32 = std::complex<float>;

                    /** @brief Holds the order of the product. */
                    static constexpr std::int64_t K_ORDER = 1024;

                    /** @brief Holds the floating-point operations of a term: four multiply-adds. */
                    static constexpr double K_FLOPS_PER_TERM = 8.0;

                    /** @brief Times one shape on the ColumnMajor product and prints its row. */
                    template<typename Shape>
                    static void time_shape(const char* name, sycl::queue& q,
                                           const Device::Profile& profile, const C32* a,
                                           const C32* b, C32* c)
                    {
                        print_row_head("C32", K_ORDER, K_ORDER, K_ORDER, name);
                        if (!hosts_shape<Shape>(profile))
                        {
                            std::printf("  skipped: the device cannot host the work-group\n");
                            return;
                        }

                        const Kernels::OperandAccess access = Kernels::operand_access(
                            Core::Layout::ColumnMajor, Core::Transpose::NoTrans, K_ORDER);
                        const Bench::Timing timing = Bench::time_iterations([&]()
                        {
                            Kernels::SYCL::Detail::gemm_local_tiled<C32, Shape>(
                                q, K_ORDER, K_ORDER, K_ORDER, C32(1.0F), a, access, 0, b, access, 0,
                                C32(0.0F), c, access, 0, 1, {},
                                Kernels::GemmIdentityEpilogue{}).wait();
                        });
                        const double order = static_cast<double>(K_ORDER);
                        print_row_timing(K_FLOPS_PER_TERM * order * order * order, timing);
                    }
            };
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
