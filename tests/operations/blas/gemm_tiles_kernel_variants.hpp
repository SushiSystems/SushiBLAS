/**************************************************************************/
/* gemm_tiles_kernel_variants.hpp                                         */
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
 * @file gemm_tiles_kernel_variants.hpp
 * @brief Declares the mode that times the YOLOv4 products through every kernel variant.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdio>
#include <string>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_split_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_split.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_packed.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

#include "operations/blas/gemm_tiles_planned_rows.hpp"
#include "operations/blas/gemm_tiles_timed_product.hpp"
#include "operations/blas/yolov4_gemm_shapes.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmTiles
        {
            /** @brief Times each kernel of the library on each product, planned or skipped. */
            class KernelVariants final
            {
                public:
                    /** @brief Holds the option that selects the mode. */
                    static constexpr const char* K_OPTION = "--variants";

                    /** @brief Times every variant on every YOLOv4 product. */
                    static void run(sycl::queue& q, const Device::Profile& profile)
                    {
                        for (const YoloShape& shape : K_YOLOV4_SHAPES)
                        {
                            const TimedProduct p(q, profile, shape);
                            time_strategy("Automatic", Kernels::GemmStrategy::automatic(), p);
                            time_strategy("No local", Kernels::GemmStrategy::no_local(), p);
                            time_roles(p);
                            time_packed(p);
                            time_planned_slices(p);
                            time_depth_split(p);
                            time_joint_matrix(p);
                            std::printf("\n");
                        }
                    }

                private:
                    /** @brief Times the tiled kernel in each role the device admits. */
                    static void time_roles(const TimedProduct& p)
                    {
                        for (const Kernels::GemmTileTraits& shape :
                             Kernels::gemm_tile_traits<float>())
                        {
                            if (Kernels::admits_gemm_tile(p.profile, shape))
                                time_strategy(
                                    "Local tiled " + std::string(Kernels::to_string(shape.role)),
                                    Kernels::GemmStrategy::local_tiled(shape.role), p);
                        }
                    }

                    /** @brief Times the packed kernel, pinned to the device's own blocking. */
                    static void time_packed(const TimedProduct& p)
                    {
                        const Kernels::PackedBlockingOverride packing{p.profile.blocking,
                                                                      p.profile.compute_units};
                        const Kernels::PackedProductPlan plan = Kernels::plan_packed_product<float>(
                            p.profile, p.shape.m, p.shape.n, p.shape.k, 1, packing);
                        if (!plan.selected)
                            return skip_row("Packed", p.shape, "the blocking plans no block");

                        const Bench::DeviceArray<unsigned char> scratch(
                            p.queue, std::max<std::size_t>(plan.scratch_bytes, 1),
                            static_cast<unsigned char>(0));
                        time_row("Packed", p.shape, [&]()
                        {
                            Kernels::SYCL::gemm<float>(
                                p.queue, Core::Layout::RowMajor, p.shape.trans_a, p.shape.trans_b,
                                p.shape.m, p.shape.n, p.shape.k, 1.0F, p.a.get(), p.lda, 0,
                                p.b.get(), p.ldb, 0, 0.0F, p.c.get(), p.shape.n, 0, 1,
                                scratch.get(), plan.scratch_bytes, {},
                                Kernels::GemmIdentityEpilogue{}, packing).wait();
                        });
                    }

                    /** @brief Times the depth split, also where the library runs another kernel. */
                    static void time_depth_split(const TimedProduct& p)
                    {
                        const Kernels::DepthSplitPlan plan = Kernels::shape_depth_split<float>(
                            p.profile, p.shape.m, p.shape.n, 1,
                            Kernels::SYCL::Detail::has_contiguous_rows(p.b_access));
                        if (plan.width == 0)
                            return skip_row("Depth split", p.shape,
                                            "the device cannot host its work-group");

                        time_row("Depth split", p.shape, [&]()
                        {
                            Kernels::SYCL::Detail::gemm_depth_split<float>(
                                p.queue, plan, p.shape.m, p.shape.n, p.shape.k, 1.0F, p.a.get(),
                                p.a_access, 0, p.b.get(), p.b_access, 0, 0.0F, p.c.get(),
                                p.c_access, 0, 1, {}, Kernels::GemmIdentityEpilogue{}).wait();
                        });
                    }

                    /** @brief Times the matrix units on the product in HALF, where they fit it. */
                    static void time_joint_matrix(const TimedProduct& p)
                    {
                        using sycl::half;
                        constexpr const char* name = "Joint matrix HALF";
                        if (!p.profile.supports_fp16)
                            return skip_row(name, p.shape, "the device has no HALF");

                        const Bench::DeviceArray<half> a(
                            p.queue, static_cast<std::size_t>(p.shape.m * p.shape.k), half(1.0F));
                        const Bench::DeviceArray<half> b(
                            p.queue, static_cast<std::size_t>(p.shape.k * p.shape.n), half(0.5F));
                        const Bench::DeviceArray<half> c(
                            p.queue, static_cast<std::size_t>(p.shape.m * p.shape.n), half(0.0F));
                        if (!Kernels::SYCL::Detail::joint_matrix_fits(
                                p.profile, p.shape.m, p.shape.n, p.shape.k, a.get(), p.a_access, 0,
                                b.get(), p.b_access, 0, 1))
                            return skip_row(name, p.shape,
                                            "the matrix units do not fit the product");

                        time_row(name, p.shape, [&]()
                        {
                            Kernels::SYCL::gemm_joint_matrix(
                                p.queue, p.shape.m, p.shape.n, p.shape.k, half(1.0F), a.get(),
                                p.a_access, 0, b.get(), p.b_access, 0, half(0.0F), c.get(),
                                p.c_access, 0, 1, {}, Kernels::GemmIdentityEpilogue{}).wait();
                        });
                    }
            };
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
