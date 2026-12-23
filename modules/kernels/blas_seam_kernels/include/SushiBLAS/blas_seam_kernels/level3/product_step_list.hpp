/**************************************************************************/
/* product_step_list.hpp                                                  */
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
 * @file product_step_list.hpp
 * @brief Declares ProductStepList, which plans a product by running steps until one settles it.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Lists planning steps in the order a product tries them.
         * @tparam Steps Each has `template<typename T> static bool settle(const ProductRequest&,
         *         ProductPlan&) noexcept`, which writes its own fields of the plan and returns
         *         whether the kernel is settled.
         */
        template<typename... Steps>
        struct ProductStepList
        {
            /** @brief Returns the plan of the first step that settles a product of T. */
            template<typename T>
            [[nodiscard]] static ProductPlan plan(const ProductRequest& request) noexcept
            {
                ProductPlan plan;
                static_cast<void>((Steps::template settle<T>(request, plan) || ...));
                return plan;
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
