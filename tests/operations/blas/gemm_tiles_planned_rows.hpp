/**************************************************************************/
/* gemm_tiles_planned_rows.hpp                                            */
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
 * @file gemm_tiles_planned_rows.hpp
 * @brief Declares the rows of a product on a pinned strategy and on the library's depth slices.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <cstddef>
#include <string>

#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_sliced.hpp>
#include <SushiBLAS/benchmark_harness/device_array.hpp>

#include "operations/blas/gemm_tiles_timed_product.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmTiles
        {
            /** @brief Holds the most bytes of partial sums one timed plan may take. */
            inline constexpr std::size_t K_MAX_SLICE_SCRATCH_BYTES = std::size_t{1} << 30;

            /** @brief Launches a product cut into the depth slices of a plan. */
            [[nodiscard]] inline sycl::event launch_slices(const TimedProduct& p,
                                                           const Kernels::GemmDepthSlicePlan& plan,
                                                           float* scratch)
            {
                return Kernels::SYCL::Detail::gemm_depth_sliced<float>(
                    p.queue, plan, p.shape.m, p.shape.n, p.shape.k, 1.0F, p.a.get(), p.a_access, 0,
                    p.b.get(), p.b_access, 0, 0.0F, p.c.get(), p.c_access, 0, 1, scratch, {},
                    Kernels::GemmIdentityEpilogue{});
            }

            /** @brief Times the kernel a strategy pins and prints its row. */
            inline void time_strategy(const std::string& name, Kernels::GemmStrategy strategy,
                                      const TimedProduct& p)
            {
                time_row(name.c_str(), p.shape, [&]()
                {
                    Kernels::SYCL::gemm_accessed<float>(
                        p.queue, p.shape.m, p.shape.n, p.shape.k, 1.0F, p.a.get(), p.a_access, 0,
                        p.b.get(), p.b_access, 0, 0.0F, p.c.get(), p.c_access, 0, 1, {},
                        Kernels::GemmIdentityEpilogue{}, strategy).wait();
                });
            }

            /** @brief Times the depth slices the library plans and prints their row. */
            inline void time_planned_slices(const TimedProduct& p)
            {
                const Kernels::GemmDepthSlicePlan plan = Kernels::plan_gemm_depth_slices<float>(
                    p.profile, p.shape.m, p.shape.n, p.shape.k, 1, Device::gemm_tile_pin());
                if (plan.slices < 2 || plan.scratch_bytes > K_MAX_SLICE_SCRATCH_BYTES)
                {
                    skip_row("Depth sliced", p.shape, "the library plans no depth slices");
                    return;
                }
                const Bench::DeviceArray<float> scratch(p.queue, plan.scratch_bytes / sizeof(float),
                                                        0.0F);
                time_row("Depth sliced", p.shape,
                         [&]() { launch_slices(p, plan, scratch.get()).wait(); });
            }
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
