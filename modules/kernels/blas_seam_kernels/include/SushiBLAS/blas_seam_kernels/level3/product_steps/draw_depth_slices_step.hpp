/**************************************************************************/
/* draw_depth_slices_step.hpp                                             */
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
 * @file draw_depth_slices_step.hpp
 * @brief Declares the planning step that draws the depth slices a product can fall back to.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/product_matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /**
             * @brief Draws the slices every plan with scratch can fall back to, a matrix policy's
             *        else a tile's, and settles no product.
             */
            struct DrawDepthSlices
            {
                /**
                 * @brief Fills the slices of @p plan; returns false.
                 * @pre DrawPrecision ran on the plan.
                 */
                template<typename T>
                [[nodiscard]] static bool settle(const ProductRequest& request,
                                                 ProductPlan& plan) noexcept
                {
                    if (!request.scratch_available || !request.store.writes_every_block)
                        return false;
                    const ProductProblem& p = request.problem;
                    const MatrixPolicyChoice policy = product_matrix_policy<T>(request, true);
                    plan.slices = policy.runs()
                                      ? plan_joint_matrix_depth_slices(
                                            request.profile, p.m, p.n, p.k, p.batch_size,
                                            policy, request.pin)
                                      : plan_gemm_depth_slices<T>(request.profile, p.m, p.n, p.k,
                                                                  p.batch_size, request.pin);
                    plan.slices.precision = plan.precision;
                    return false;
                }
            };
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
