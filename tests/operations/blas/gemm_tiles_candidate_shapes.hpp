/**************************************************************************/
/* gemm_tiles_candidate_shapes.hpp                                        */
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
 * @file gemm_tiles_candidate_shapes.hpp
 * @brief Declares the mode that times the FLOAT32 candidate shapes on the YOLOv4 products.
 * @author Mustafa Garip
 * @see tests/README.md
 */

#pragma once

#include <cstdio>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_candidates.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>

#include "operations/blas/gemm_tiles_timed_product.hpp"
#include "operations/blas/yolov4_gemm_shapes.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace GemmTiles
        {
            /** @brief Times each candidate shape beside the catalog shapes it derives from. */
            class CandidateShapes final
            {
                public:
                    /** @brief Holds the option that selects the mode. */
                    static constexpr const char* K_OPTION = "--candidates";

                    /** @brief Times every candidate on every YOLOv4 product. */
                    static void run(sycl::queue& q, const Device::Profile& profile)
                    {
                        for (const YoloShape& shape : K_YOLOV4_SHAPES)
                        {
                            time_product(TimedProduct(q, profile, shape));
                            std::printf("\n");
                        }
                    }

                private:
                    /** @brief Names the pipeline that loads a K tile in its own iteration. */
                    using Staged = Kernels::GemmStagedPipeline;

                    /** @brief Names the pipeline that loads the next K tile one tile ahead. */
                    using Prefetched = Kernels::GemmPrefetchedPipeline;

                    /** @brief Names the fetch inlined into the kernel loop. */
                    using Inlined = Kernels::GemmInlinedFetch;

                    /** @brief Times one shape on a product and prints its row. */
                    template<typename Shape>
                    static void time_shape(const char* name, const TimedProduct& p)
                    {
                        if (!hosts_shape<Shape>(p.profile))
                            return skip_row(name, p.shape, "the device cannot host the work-group");
                        time_row(name, p.shape, [&]() { launch_tile<Shape>(p).wait(); });
                    }

                    /** @brief Times every candidate on one product. */
                    static void time_product(const TimedProduct& p)
                    {
                        using namespace Kernels;
                        using Role = GemmTileRole;

                        time_shape<GemmTile<float, Role::Balanced>>("Balanced", p);
                        time_shape<GemmPrefetchedTile<float, Role::Balanced>>(
                            "Balanced Prefetched", p);
                        time_shape<GemmTile<float, Role::Wide>>("Wide", p);
                        time_shape<GemmPrefetchedTile<float, Role::Wide>>("Wide Prefetched", p);
                        time_shape<GemmInlinedTile<float, Role::Wide>>("Wide Inlined", p);
                        time_shape<GemmTile<float, Role::Compact>>("Compact", p);
                        time_shape<GemmInlinedTile<float, Role::Compact>>("Compact Inlined", p);
                        time_shape<GemmStagedTile<float, Role::Large>>("Large Staged", p);
                        time_shape<GemmTile<float, Role::Large>>("Large", p);
                        time_shape<GemmInlinedTile<float, Role::Balanced>>("Balanced Inlined", p);
                        time_shape<GemmInlinedTile<float, Role::Large>>("Large Inlined", p);
                        time_shape<GemmLargeDepthTile<float, 8>>("Large K8", p);
                        time_shape<GemmLargeDepthTile<float, 32>>("Large K32", p);
                        time_shape<GemmThinWideTile<float, 16>>("ThinWide K16", p);
                        time_shape<GemmThinWideTile<float, 32>>("ThinWide K32", p);
                        time_shape<GemmThinWideTile<float, 16, Prefetched>>(
                            "ThinWide K16 Prefetched", p);
                        time_shape<GemmHalfLargeTile<float, 8>>("HalfLarge K8", p);
                        time_shape<GemmHalfLargeTile<float, 16>>("HalfLarge K16", p);
                        time_shape<GemmHalfLargeTile<float, 32>>("HalfLarge K32", p);
                        time_shape<GemmDenseSmallTile<float, 16>>("DenseSmall K16", p);
                        time_shape<GemmDenseSmallTile<float, 32>>("DenseSmall K32", p);
                        time_shape<GemmDenseSmallTile<float, 16, Staged, Inlined>>(
                            "DenseSmall K16 Inlined", p);
                        time_shape<GemmDenseSmallTile<float, 32, Staged, Inlined>>(
                            "DenseSmall K32 Inlined", p);
                        time_shape<GemmDenseSmallTile<float, 16, Prefetched, Inlined>>(
                            "DenseSmall K16 Prefetched Inlined", p);
                        time_shape<GemmLargeDepthTile<float, 8, Prefetched, Inlined>>(
                            "Large K8 Inlined", p);
                        time_shape<GemmLargeDepthTile<float, 16, Staged, Inlined>>(
                            "Large Staged Inlined", p);
                        time_shape<GemmHalfLargeTile<float, 8, Staged, Inlined>>(
                            "HalfLarge K8 Inlined", p);
                        time_shape<GemmThinWideTile<float, 16, Staged, Inlined>>(
                            "ThinWide K16 Inlined", p);
                    }
            };
        } // namespace GemmTiles
    } // namespace Test
} // namespace SushiBLAS
