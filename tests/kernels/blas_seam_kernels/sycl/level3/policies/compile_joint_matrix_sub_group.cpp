/**************************************************************************/
/* compile_joint_matrix_sub_group.cpp                                     */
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
 * @file compile_joint_matrix_sub_group.cpp
 * @brief Checks at compile time that the sub-groups of a block hold every one of its sums; the
 *        build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/intel_xmx_slm_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/joint_matrix_sub_group.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_joint_matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    /** @brief Returns the sums of C the sub-groups of one work-group hold. */
    template<typename Block, typename Shape>
    [[nodiscard]] constexpr int sums_of_a_group() noexcept
    {
        using Unit = Policies::JointMatrixSubGroup<Block, Shape>;
        return Unit::K_SUB_GROUPS * Unit::K_ROWS * Unit::K_COLS * Shape::K_ROWS * Shape::K_COLS;
    }

    using Block = Kernels::GemmJointMatrixTile;
    using Padded = Kernels::PaddedTileLayout<128, Kernels::TileOrder::DepthContiguous>;
    using Warp = Policies::NvptxJointMatrixShape<Padded, Padded>;
    using Dpas = Policies::IntelXmxSlmShape<Kernels::DepthPairLayout<128>,
                                            Kernels::PackedPairLayout<64>>;

    static_assert(sums_of_a_group<Block, Warp>() == Block::K_BLOCK_M * Block::K_BLOCK_N,
                  "four warps cover a block with 16 x 16 products");
    static_assert(sums_of_a_group<Block, Dpas>() == Block::K_BLOCK_M * Block::K_BLOCK_N,
                  "sixteen sub-groups cover a block with 8 x 8 products");
} // namespace SushiBLAS
