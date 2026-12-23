/**************************************************************************/
/* amd_mfma_wave64_policy.hpp                                             */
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
 * @file amd_mfma_wave64_policy.hpp
 * @brief Declares the HALF policy of AMD CDNA: MFMA at 64 lanes.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_fragment_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/amd_matrix_wave.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Multiplies in one v_mfma_f32_16x16x16_f16. */
                struct MfmaWave64
                {
                    using Lanes = AmdMfmaLanes; /**< What each lane holds. */

#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__) && \
    (defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || \
     defined(__gfx941__) || defined(__gfx942__))
                    using Operand = AmdHalves4; /**< The halves of one lane. */
                    using Sums = AmdFloats4;    /**< The sums of one lane. */

                    /** @brief Whether the pass has the instruction. */
                    static constexpr bool K_COMPILED = true;

                    /** @brief Returns @p sums with the product of @p a and @p b added. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Sums add(Operand a, Operand b,
                                                                         Sums sums) noexcept
                    {
                        return __builtin_amdgcn_mfma_f32_16x16x16f16(a, b, sums, 0, 0, 0);
                    }
#else
                    /** @brief Whether the pass has the instruction. */
                    static constexpr bool K_COMPILED = false;
#endif
                };

                /** @brief Sums a block with v_mfma_f32_16x16x16_f16. */
                template<typename Block, TileOrder OrderA, TileOrder OrderB>
                struct MatrixPolicy<MatrixPolicies::AmdMfmaWave64, Block, OrderA, OrderB>
                    : AmdMatrixPolicy<Block, OrderA, OrderB, MfmaWave64>
                {

                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
