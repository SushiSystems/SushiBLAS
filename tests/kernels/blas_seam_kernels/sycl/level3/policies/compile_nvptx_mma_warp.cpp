/**************************************************************************/
/* compile_nvptx_mma_warp.cpp                                             */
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
 * @file compile_nvptx_mma_warp.cpp
 * @brief Checks at compile time that a lane of a warp keeps its share of the sums of a block; the
 *        build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_mma_warp.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    /** @brief Names a multiply no function of this file calls. */
    struct UncalledMultiply;

    /** @brief Names the warp of a policy on a block. */
    template<typename Block>
    using Warp = Policies::NvptxMmaWarp<
        Block,
        Kernels::SwizzledTileLayout<Block::K_BLOCK_M, Kernels::TileOrder::DepthContiguous>,
        Kernels::SwizzledTileLayout<Block::K_BLOCK_N, Kernels::TileOrder::DepthContiguous>,
        UncalledMultiply>;

    static_assert(sizeof(Warp<Kernels::GemmJointMatrixTile>::Accumulators) == 64 * sizeof(float),
                  "128 items share the 8192 sums of the large block");
    static_assert(sizeof(Warp<Kernels::GemmJointMatrixSmallTile>::Accumulators) ==
                      32 * sizeof(float),
                  "128 items share the 4096 sums of the small block");
} // namespace SushiBLAS
