/**************************************************************************/
/* tiled_operand_stage.hpp                                                */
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
 * @file tiled_operand_stage.hpp
 * @brief Declares which stage the compiler pass gives each kind of operand of a SIMT tile.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/async_copy_stage.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/float_run.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/gathered_run_fetch.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/half_pair_fetch.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/nvptx_cp_async.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/register_prefetch_stage.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/symmetric_stage.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Stages a strided FLOAT32 operand: by cp.async where the pass has it and
                 *        the runs of the operand are those of the tile, else through registers.
                 *
                 * The type a kernel is named by is this one, the same in every pass; only Stage
                 * differs between them.
                 * @tparam FullWidth Whether every load reads 4 floats.
                 */
                template<TileOrder Order, bool FullWidth>
                struct FloatStaging
                {
                    using Operand = TiledOperand<float, OperandAccess>; /**< What is staged. */

                    /** @brief Names the stage of this pass for a TiledOperandLayout. */
                    template<typename Layout>
                    using Stage = std::conditional_t<
                        K_HAS_CP_ASYNC && Order == TileOrder::EdgeContiguous,
                        AsyncCopyStage<Layout, FullWidth>,
                        RegisterPrefetchStage<Layout, FloatRunFetch<FullWidth>, Order>>;
                };

                /** @brief Stages a FLOAT32 operand read through one stored triangle. */
                template<typename Access>
                struct SymmetricStaging
                {
                    using Operand = TiledOperand<float, Access>; /**< What is staged. */

                    /** @brief Names the stage for a TiledOperandLayout. */
                    template<typename Layout>
                    using Stage = SymmetricStage<Layout, Access>;
                };

                /** @brief Stages a gathered FLOAT32 operand through registers. */
                template<typename Access, TileOrder Order, bool FullWidth>
                struct GatheredStaging
                {
                    using Operand = TiledOperand<float, Access>; /**< What is staged. */

                    /** @brief Names the stage for a TiledOperandLayout. */
                    template<typename Layout>
                    using Stage =
                        RegisterPrefetchStage<Layout, GatheredRunFetch<Access, FullWidth>, Order>;
                };

                /**
                 * @brief Names, as Type, the staging of a FLOAT32 operand by where its runs lie.
                 * @tparam Runs K_RUNS of the access brick.
                 * @tparam FullWidth Whether every load reads 4 floats.
                 */
                template<typename Access, OperandRuns Runs, TileOrder Order, bool FullWidth>
                struct FloatOperandStaging
                {
                    using Type = GatheredStaging<Access, Order, FullWidth>; /**< The staging. */
                };

                /** @brief Names the staging of a strided operand. */
                template<typename Access, TileOrder Order, bool FullWidth>
                struct FloatOperandStaging<Access, OperandRuns::EitherAxis, Order, FullWidth>
                {
                    using Type = FloatStaging<Order, FullWidth>; /**< The staging. */
                };

                /** @brief Names the staging of an operand read through its stored triangle. */
                template<typename Access, TileOrder Order, bool FullWidth>
                struct FloatOperandStaging<Access, OperandRuns::None, Order, FullWidth>
                {
                    using Type = SymmetricStaging<Access>; /**< The staging. */
                };

                /** @brief Stages a strided HALF operand as pairs of K-steps, through registers. */
                template<TileOrder Order>
                struct HalfPairStaging
                {
                    using Operand = TiledOperand<sycl::half, OperandAccess>; /**< What is staged. */

                    /** @brief Names the stage for a TiledOperandLayout. */
                    template<typename Layout>
                    using Stage = RegisterPrefetchStage<Layout, HalfPairFetch, Order>;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
