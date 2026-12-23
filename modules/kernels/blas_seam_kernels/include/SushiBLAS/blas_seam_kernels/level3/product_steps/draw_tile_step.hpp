/**************************************************************************/
/* draw_tile_step.hpp                                                     */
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
 * @file draw_tile_step.hpp
 * @brief Declares the planning step that draws the tile a product would launch.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_dtype.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /** @brief Draws the tile a device with dedicated local memory would launch, and settles
             *         no product. */
            struct DrawTile
            {
                /** @brief Fills the tile choice of @p plan; returns false. */
                template<typename T>
                [[nodiscard]] static bool settle(const ProductRequest& request,
                                                 ProductPlan& plan) noexcept
                {
                    const ProductProblem& p = request.problem;
                    if (request.profile.has_dedicated_local_memory)
                        plan.tile = choose_gemm_tile(
                            request.profile, gemm_tile_traits<T>(),
                            GemmTileProduct{p.m, p.n, p.k, p.batch_size, gemm_tile_dtype<T>()},
                            request.pin);
                    return false;
                }
            };
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
