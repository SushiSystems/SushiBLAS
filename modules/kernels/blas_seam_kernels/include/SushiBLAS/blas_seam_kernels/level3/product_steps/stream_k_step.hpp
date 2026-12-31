/**************************************************************************/
/* stream_k_step.hpp                                                      */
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
 * @file stream_k_step.hpp
 * @brief Declares the planning step of the stream-K launch.
 * @author Mustafa Garip
 */

#pragma once

#include <algorithm>
#include <cstddef>

#include <SushiBLAS/core/product_precision.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_dtype.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /**
             * @brief Settles a product with scratch on resident workers when an operand loads by
             *        vector, the product admits waiting groups and takes the fast Large tile, and
             *        sharing pays on one worker a unit; the scratch also holds the depth slices the
             *        plan carries.
             */
            struct StreamK
            {
                /**
                 * @brief Returns whether @p plan now shares its K tiles.
                 * @pre DrawDepthSlices ran on the plan.
                 */
                template<typename T>
                [[nodiscard]] static bool settle(const ProductRequest& request,
                                                 ProductPlan& plan) noexcept
                {
                    if (!request.problem.admits_waiting_groups || !request.scratch_available ||
                        !request.store.writes_every_block || !request.pin.empty() ||
                        !request.profile.has_dedicated_local_memory ||
                        plan.precision != Core::ProductPrecision::Float32 ||
                        !(request.a.vector_fetch || request.b.vector_fetch) ||
                        !stages_fast_float_tile<T>(GemmTileRole::Large))
                        return false;
                    const ProductProblem& p = request.problem;
                    const auto shapes = gemm_tile_traits<T>();
                    const GemmTileChoice choice = choose_gemm_tile(
                        request.profile, shapes,
                        GemmTileProduct{p.m, p.n, p.k, p.batch_size, gemm_tile_dtype<T>()},
                        request.pin);
                    if (choice.role != GemmTileRole::Large)
                        return false;
                    const StreamKPlan stream_k = plan_stream_k(
                        request.profile, p.m, p.n, p.k, p.batch_size,
                        shapes[static_cast<std::size_t>(GemmTileRole::Large)], sizeof(T));
                    if (!stream_k.runs())
                        return false;
                    plan.kind = ProductPlan::Kind::StreamK;
                    plan.role = GemmTileRole::Large;
                    plan.tile = choice;
                    plan.stream_k = stream_k;
                    plan.scratch_bytes =
                        plan.slices.slices >= 2
                            ? std::max(stream_k.scratch_bytes, plan.slices.scratch_bytes)
                            : stream_k.scratch_bytes;
                    return true;
                }
            };
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
