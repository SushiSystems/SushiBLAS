/**************************************************************************/
/* compile_prefetch_stage.cpp                                             */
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
 * @file compile_prefetch_stage.cpp
 * @brief Checks at compile time that two prefetched stages fit the bytes the host plans; the
 *        build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/native_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/prefetch_stage.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    using Block = Kernels::GemmJointMatrixTile;
    using Stage = Policies::PrefetchStage<
        Block,
        Policies::NativeTile<
            Kernels::PaddedTileLayout<128, Kernels::TileOrder::DepthContiguous>>,
        Policies::NativeTile<
            Kernels::PaddedTileLayout<64, Kernels::TileOrder::DepthContiguous>>>;

    static_assert(Stage::K_STAGES == 2, "one stage is multiplied while the other is written");
    static_assert(Stage::K_STAGES * sizeof(Stage::Tiles) ==
                      Policies::planned_local_bytes<Kernels::MatrixPolicies::NvptxJointMatrix,
                                                    Block>(),
                  "lines of 32 halves and 8 of padding are what the plan counts");
} // namespace SushiBLAS
