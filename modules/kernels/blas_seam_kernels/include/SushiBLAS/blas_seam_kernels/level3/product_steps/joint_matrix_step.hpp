/**************************************************************************/
/* joint_matrix_step.hpp                                                  */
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
 * @file joint_matrix_step.hpp
 * @brief Declares the planning step of the HALF matrix units.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/product_matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /** @brief Settles a HALF product that a matrix-unit policy of the device serves. */
            struct JointMatrix
            {
                /** @brief Returns whether @p plan now runs on the matrix units. */
                template<typename T>
                [[nodiscard]] static bool settle(const ProductRequest& request,
                                                 ProductPlan& plan) noexcept
                {
                    if (!request.store.writes_every_block ||
                        !product_matrix_policy<T>(request, false).runs())
                        return false;
                    plan.kind = ProductPlan::Kind::JointMatrix;
                    return true;
                }
            };
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
