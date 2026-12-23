/**************************************************************************/
/* compile_tiled_operand_stage.cpp                                        */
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
 * @file compile_tiled_operand_stage.cpp
 * @brief Checks at compile time which stage a pass without cp.async picks for each operand; the
 *        build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <type_traits>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/symmetric_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tiled_operand_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/float_run.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/register_prefetch_stage.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand_stage.hpp>

namespace SushiBLAS
{
    namespace Policies = Kernels::SYCL::Detail;

    using Layout = Kernels::TiledOperandLayout<128, 16, 132, 256>;
    using Symmetric =
        Policies::SymmetricStaging<Kernels::SymmetricAccess<Kernels::Unconjugated>>;
    constexpr Kernels::TileOrder K_EDGE = Kernels::TileOrder::EdgeContiguous;

    static_assert(std::is_same_v<Policies::FloatStaging<K_EDGE, true>::Stage<Layout>,
                                 Policies::RegisterPrefetchStage<
                                     Layout, Policies::FloatRunFetch<true>, K_EDGE>>,
                  "a strided operand is staged through registers without cp.async");
    static_assert(Symmetric::Stage<Layout>::K_TRANSFER == Policies::StageTransfer::Blocking,
                  "a symmetric operand is written as it is read");
} // namespace SushiBLAS
