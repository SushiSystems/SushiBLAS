/**************************************************************************/
/* gemm_tiles_slice_counts.hpp                                            */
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
 * @file gemm_tiles_slice_counts.hpp
 * @brief Declares the mode that times four tile roles over a range of depth-slice counts.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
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
            /** @brief Times the YOLOv4 products, and depths between them, cut into more slices. */
            class SliceCounts final
            {
                public:
                    /** @brief Holds the option that selects the mode. */
                    static constexpr const char* K_OPTION = "--slices";

                    /** @brief Times Dense, Large, Compact and Balanced at every count. */
                    static void run(sycl::queue& q, const Device::Profile& profile)
                    {
                        using Role = Kernels::GemmTileRole;
                        for (const YoloShape& shape : products())
                        {
                            const TimedProduct p(q, profile, shape);
                            for (const std::int64_t wanted : K_COUNTS)
                            {
                                time_role<Role::Dense>(p, wanted);
                                time_role<Role::Large>(p, wanted);
                                time_role<Role::Compact>(p, wanted);
                                time_role<Role::Balanced>(p, wanted);
                            }
                        }
                    }

                private:
                    /** @brief Holds the counts asked for. */
                    static constexpr std::array<std::int64_t, 11> K_COUNTS = {
                        1, 2, 4, 8, 16, 32, 64, 128, 256, 512, 1024};

                    /** @brief Returns the YOLOv4 products and three of them at depths between. */
                    [[nodiscard]] static std::vector<YoloShape> products()
                    {
                        constexpr Core::Transpose trans = Core::Transpose::Trans;
                        constexpr Core::Transpose plain = Core::Transpose::NoTrans;
                        std::vector<YoloShape> shapes = K_YOLOV4_SHAPES;
                        for (const std::int64_t k : {23104, 46208, 92416})
                        {
                            shapes.push_back({"dW", trans, plain, 64, 288, k});
                            shapes.push_back({"dW", trans, plain, 64, 64, k});
                            shapes.push_back({"dW", trans, plain, 256, 1152, k});
                        }
                        return shapes;
                    }

                    /** @brief Times a role at about wanted slices, where K can be cut so. */
                    template<Kernels::GemmTileRole Role>
                    static void time_role(const TimedProduct& p, std::int64_t wanted)
                    {
                        using Shape = Kernels::GemmTile<float, Role>;
                        using Kernels::Indexing::ceil_div;
                        if (!hosts_shape<Shape>(p.profile))
                            return;

                        const std::int64_t tile_k = Shape::K_TILE_K;
                        const std::int64_t depth =
                            ceil_div(ceil_div(p.shape.k, wanted), tile_k) * tile_k;
                        const std::int64_t slices = ceil_div(p.shape.k, depth);
                        const std::size_t bytes =
                            static_cast<std::size_t>(slices * p.shape.m * p.shape.n) *
                            sizeof(float);
                        if ((wanted > 1 && slices < 2) || bytes > K_MAX_SLICE_SCRATCH_BYTES)
                            return;

                        if (wanted == 1)
                        {
                            print_row(p.shape, Role, 1,
                                      Bench::time_iterations(
                                          [&]() { launch_tile<Shape>(p).wait(); }));
                            return;
                        }
                        const Bench::DeviceArray<float> scratch(p.queue, bytes / sizeof(float),
                                                                0.0F);
                        const Kernels::GemmDepthSlicePlan plan{slices, depth, bytes, Role};
                        print_row(p.shape, Role, slices,
                                  Bench::time_iterations(
                                      [&]() { launch_slices(p, plan, scratch.get()).wait(); }));
                    }

                    /** @brief Prints the median and shortest time of a role at a count. */
                    static void print_row(const YoloShape& shape, Kernels::GemmTileRole role,
                                          std::int64_t slices, const Bench::Timing& timing)
                    {
                        std::printf("slices %-3s %5lld x %5lld x %6lld  %-8s %5lld  %10.3f ms  "
                                    "min %10.3f ms\n",
                                    shape.role, static_cast<long long>(shape.m),
                                    static_cast<long long>(shape.n),
                                    static_cast<long long>(shape.k),
                                    Kernels::to_string(role).data(), static_cast<long long>(slices),
                                    timing.median_seconds * 1.0e3, timing.min_seconds * 1.0e3);
                    }
            };
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
