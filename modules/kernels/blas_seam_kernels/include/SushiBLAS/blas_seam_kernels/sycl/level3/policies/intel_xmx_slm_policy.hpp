/**************************************************************************/
/* intel_xmx_slm_policy.hpp                                               */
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
 * @file intel_xmx_slm_policy.hpp
 * @brief Declares the HALF policy of Xe-HPG: DPAS at 8 lanes from packed local memory.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/INTEL_XE_KERNELS.md
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_fragment.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_sub_group.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/paired_tile.hpp>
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
                /**
                 * @brief Describes the 8 x 8 x 16 product of an 8-lane sub-group, which reads op(A)
                 *        row-major and op(B) packed.
                 * @tparam LayoutA The DepthPairLayout of op(A).
                 * @tparam LayoutB The PackedPairLayout of op(B).
                 */
                template<typename LayoutA, typename LayoutB>
                struct IntelXmxSlmShape
                {
                    static constexpr int K_LANES = 8; /**< Work-items of the sub-group. */
                    static constexpr int K_ROWS = 8;  /**< Rows of C of one product. */
                    static constexpr int K_COLS = 8;  /**< Columns of C of one product. */

                    /** @brief The order of op(A). */
                    static constexpr MatrixLayout K_A_ORDER = MatrixLayout::row_major;

                    /** @brief The order of op(B). */
                    static constexpr MatrixLayout K_B_ORDER = MatrixLayout::ext_intel_packed;

                    static constexpr int K_A_STRIDE = LayoutA::K_STRIDE; /**< Halves a line of A. */
                    static constexpr int K_B_STRIDE = LayoutB::K_STRIDE; /**< Halves a line of B. */

                    /** @brief Returns the offset of element (row, k) of op(A); k is even. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int a_offset(
                        int row, int k) noexcept
                    {
                        return LayoutA::offset_of(row, k / 2);
                    }

                    /** @brief Returns the offset of element (k, col) of op(B); k is even. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int b_offset(
                        int col, int k) noexcept
                    {
                        return LayoutB::offset_of(col, k / 2);
                    }
                };

                /** @brief Sums a block from two prefetched stages with DPAS at 8 lanes. */
                template<typename Block, TileOrder OrderA, TileOrder OrderB>
                struct MatrixPolicy<MatrixPolicies::IntelXmxSlm, Block, OrderA, OrderB>
                    : FixedLaneProperties<8>
                {
                    /** @brief Where op(A) lies in a stage. */
                    using LayoutA = DepthPairLayout<Block::K_BLOCK_M>;

                    /** @brief Where op(B) lies in a stage. */
                    using LayoutB = PackedPairLayout<Block::K_BLOCK_N>;

                    /** @brief The work-group. */
                    using Group = StagedMatrixGroup<
                        PrefetchStage<Block, PairedTile<Block::K_BLOCK_M, OrderA, LayoutA>,
                                      PairedTile<Block::K_BLOCK_N, OrderB, LayoutB>>,
                        JointMatrixSubGroup<Block, IntelXmxSlmShape<LayoutA, LayoutB>>>;

                    /** @brief Whether the pass compiles the body. */
                    static constexpr bool K_COMPILED = K_PASS_IS_SPIRV;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
