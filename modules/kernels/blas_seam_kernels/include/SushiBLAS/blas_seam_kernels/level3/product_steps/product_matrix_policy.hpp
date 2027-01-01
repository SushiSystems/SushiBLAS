/**************************************************************************/
/* product_matrix_policy.hpp                                              */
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
 * @file product_matrix_policy.hpp
 * @brief Declares product_matrix_policy, the matrix-unit policy a planned product runs on.
 * @author Mustafa Garip
 */

#pragma once

#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace ProductSteps
        {
            /**
             * @brief Returns the matrix-unit policy a product of T runs, whole or in depth
             *        slices: none unless T is HALF and both operands load fragments.
             */
            template<typename T>
            [[nodiscard]] inline MatrixPolicyChoice product_matrix_policy(
                const ProductRequest& request, bool sliced) noexcept
            {
                const OperandTraits& a = request.a;
                const OperandTraits& b = request.b;
                if (!std::is_same<T, sycl::half>::value || !a.matrix_fragments ||
                    !b.matrix_fragments)
                    return MatrixPolicyChoice{};
                const ProductProblem& problem = request.problem;
                return choose_matrix_policy(
                    request.profile,
                    MatrixProduct{problem.m, problem.n, problem.k, problem.batch_size,
                                  a.rows_contiguous, b.rows_contiguous, a.lead, b.lead, sliced,
                                  a.gathered || b.gathered});
            }
        } // namespace ProductSteps
    } // namespace Kernels
} // namespace SushiBLAS
