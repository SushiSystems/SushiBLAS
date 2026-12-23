/**************************************************************************/
/* depth_split_step.hpp                                                   */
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
 * @file depth_split_step.hpp
 * @brief Declares the planning step of the depth split.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_split_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /** @brief Settles a product whose K extent the items of a work-group share. */
            struct DepthSplit
            {
                /**
                 * @brief Returns whether @p plan now splits its depth, weighed against the tile
                 *        the product would otherwise launch.
                 * @pre DrawTile ran on the plan.
                 */
                template<typename T>
                [[nodiscard]] static bool settle(const ProductRequest& request,
                                                 ProductPlan& plan) noexcept
                {
                    if (!request.store.writes_every_block)
                        return false;
                    const ProductProblem& p = request.problem;
                    const auto shapes = gemm_tile_traits<T>();
                    const GemmTileTraits& tiled = shapes[static_cast<std::size_t>(
                        plan.tile.role.value_or(GemmTileRole::Balanced))];
                    plan.split = plan_depth_split<T>(request.profile, p.m, p.n, p.k, p.batch_size,
                                                     request.b.rows_contiguous, tiled);
                    if (plan.split.width == 0)
                        return false;
                    plan.kind = ProductPlan::Kind::DepthSplit;
                    return true;
                }
            };
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
