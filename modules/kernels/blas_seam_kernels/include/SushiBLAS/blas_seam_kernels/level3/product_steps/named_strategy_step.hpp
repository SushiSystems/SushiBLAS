/**************************************************************************/
/* named_strategy_step.hpp                                                */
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
 * @file named_strategy_step.hpp
 * @brief Declares the planning step that takes the kernel a caller names.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /** @brief Settles a product whose strategy names its kernel. */
            struct NamedStrategy
            {
                /** @brief Returns whether the strategy names a kernel, now the one of @p plan. */
                template<typename T>
                [[nodiscard]] static bool settle(const ProductRequest& request,
                                                 ProductPlan& plan) noexcept
                {
                    switch (request.strategy.kind)
                    {
                        case GemmStrategyKind::LocalTiled:
                            plan.kind = ProductPlan::Kind::Tiled;
                            plan.role = request.strategy.role;
                            return true;
                        case GemmStrategyKind::NoLocal:
                            plan.kind = ProductPlan::Kind::NoLocal;
                            return true;
                        case GemmStrategyKind::Automatic:
                            return false;
                    }
                    return false;
                }
            };
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
