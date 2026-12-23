/**************************************************************************/
/* nvptx_mma_sm75_policy.hpp                                              */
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
 * @file nvptx_mma_sm75_policy.hpp
 * @brief Declares the HALF policy of NVIDIA sm_75: prefetched stages and mma.sync m16n8k8.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/native_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_mma_warp.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/prefetch_stage.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/staged_matrix_group.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Multiplies 16 K-steps in two mma.sync m16n8k8, the earlier 8 first. */
                struct MmaM16N8K8Pair
                {
                    /** @brief Adds a 16 x 8 x 16 product to the lane's four sums. */
                    SUSHIBLAS_ALWAYS_INLINE static void add(float (&d)[4],
                                                            const std::uint32_t (&a)[4],
                                                            const std::uint32_t* b) noexcept
                    {
                        // Registers 0 and 1 of A hold K-steps 0 to 7 of its two row halves.
                        add_half(d, a[0], a[1], b[0]);
                        add_half(d, a[2], a[3], b[1]);
                    }

                    private:
                        /** @brief Adds a 16 x 8 x 8 product. */
                        SUSHIBLAS_ALWAYS_INLINE static void add_half(float (&d)[4],
                                                                     std::uint32_t a_upper,
                                                                     std::uint32_t a_lower,
                                                                     std::uint32_t b) noexcept
                        {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 750)
                            asm volatile(
                                "mma.sync.aligned.m16n8k8.row.col.f32.f16.f16.f32 "
                                "{%0, %1, %2, %3}, {%4, %5}, {%6}, {%0, %1, %2, %3};\n"
                                : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3])
                                : "r"(a_upper), "r"(a_lower), "r"(b));
#else
                            static_cast<void>(d);
                            static_cast<void>(a_upper);
                            static_cast<void>(a_lower);
                            static_cast<void>(b);
#endif
                        }
                };

                /** @brief Sums a block from two prefetched stages with mma.sync m16n8k8. */
                template<typename Block, TileOrder OrderA, TileOrder OrderB>
                struct MatrixPolicy<MatrixPolicies::NvptxMmaSm75, Block, OrderA, OrderB>
                    : DefaultKernelProperties
                {
                    /** @brief Where op(A) lies in a stage. */
                    using LayoutA = SwizzledTileLayout<Block::K_BLOCK_M, OrderA>;

                    /** @brief Where op(B) lies in a stage. */
                    using LayoutB = SwizzledTileLayout<Block::K_BLOCK_N, OrderB>;

                    /** @brief The work-group. */
                    using Group =
                        StagedMatrixGroup<PrefetchStage<Block, NativeTile<LayoutA>,
                                                        NativeTile<LayoutB>>,
                                          NvptxMmaWarp<Block, LayoutA, LayoutB, MmaM16N8K8Pair>>;

                    /** @brief Whether the pass compiles the body. */
                    static constexpr bool K_COMPILED = K_PASS_CUDA_ARCH >= 750;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
