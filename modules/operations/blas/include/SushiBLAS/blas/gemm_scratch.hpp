/**************************************************************************/
/* gemm_scratch.hpp                                                       */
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
 * @file gemm_scratch.hpp
 * @brief Declares the plan a GEMM sizes its scratch lease from.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas/product_scratch.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /**
         * @brief Returns the plan a GEMM of dtype draws with scratch on a device: the packed
         *        product, else stream-K, else depth slices, else a kind without scratch.
         * @param a What Kernels::describe_operand_strides reads of op(A); B likewise.
         */
        [[nodiscard]] inline Kernels::ProductPlan
        plan_gemm(Core::DataType dtype, const Device::Profile& profile,
                  const Kernels::ProductProblem& problem, const Kernels::OperandTraits& a,
                  const Kernels::OperandTraits& b) noexcept
        {
            return plan_scratched_product(dtype, profile, problem, a, b, Kernels::StoreTraits{});
        }
    } // namespace Internal
} // namespace SushiBLAS
