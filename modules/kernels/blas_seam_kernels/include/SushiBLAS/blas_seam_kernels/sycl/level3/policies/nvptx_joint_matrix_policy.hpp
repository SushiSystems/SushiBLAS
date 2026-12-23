/**************************************************************************/
/* nvptx_joint_matrix_policy.hpp                                          */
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
 * @file nvptx_joint_matrix_policy.hpp
 * @brief Declares the HALF policy of every NVIDIA Tensor Core image: SYCL joint_matrix.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_fragment.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_sub_group.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/native_tile.hpp>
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
                 * @brief Describes the 16 x 16 x 16 product of a warp, which loads either order.
                 * @tparam LayoutA The PaddedTileLayout of op(A); @tparam LayoutB of op(B).
                 */
                template<typename LayoutA, typename LayoutB>
                struct NvptxJointMatrixShape
                {
                    static constexpr int K_LANES = 32; /**< Work-items of the sub-group. */
                    static constexpr int K_ROWS = 16;  /**< Rows of C of one product. */
                    static constexpr int K_COLS = 16;  /**< Columns of C of one product. */

                    /** @brief The order of op(A), whose rows are edge elements. */
                    static constexpr MatrixLayout K_A_ORDER =
                        LayoutA::Share::K_DEPTH ? MatrixLayout::row_major : MatrixLayout::col_major;

                    /** @brief The order of op(B), whose columns are edge elements. */
                    static constexpr MatrixLayout K_B_ORDER =
                        LayoutB::Share::K_DEPTH ? MatrixLayout::col_major : MatrixLayout::row_major;

                    static constexpr int K_A_STRIDE = LayoutA::K_STRIDE; /**< Halves a line of A. */
                    static constexpr int K_B_STRIDE = LayoutB::K_STRIDE; /**< Halves a line of B. */

                    /** @brief Returns the offset of element (row, k) of op(A). */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int a_offset(
                        int row, int k) noexcept
                    {
                        return LayoutA::element_of(row, k);
                    }

                    /** @brief Returns the offset of element (k, col) of op(B). */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int b_offset(
                        int col, int k) noexcept
                    {
                        return LayoutB::element_of(col, k);
                    }
                };

                /** @brief Sums a block from two prefetched stages with joint_matrix products. */
                template<typename Block, TileOrder OrderA, TileOrder OrderB>
                struct MatrixPolicy<MatrixPolicies::NvptxJointMatrix, Block, OrderA, OrderB>
                    : DefaultKernelProperties
                {
                    /** @brief Where op(A) lies in a stage. */
                    using LayoutA = PaddedTileLayout<Block::K_BLOCK_M, OrderA>;

                    /** @brief Where op(B) lies in a stage. */
                    using LayoutB = PaddedTileLayout<Block::K_BLOCK_N, OrderB>;

                    /** @brief The work-group. */
                    using Group = StagedMatrixGroup<
                        PrefetchStage<Block, NativeTile<LayoutA>, NativeTile<LayoutB>>,
                        JointMatrixSubGroup<Block, NvptxJointMatrixShape<LayoutA, LayoutB>>>;

                    /** @brief Whether the pass compiles the body. */
                    static constexpr bool K_COMPILED = K_PASS_CUDA_ARCH >= 700;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
