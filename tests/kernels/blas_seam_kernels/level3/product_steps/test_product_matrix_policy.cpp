/**************************************************************************/
/* test_product_matrix_policy.cpp                                         */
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
 * @file test_product_matrix_policy.cpp
 * @brief Tests which element types and operands a matrix-unit policy is looked up for.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/product_matrix_policy.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the policy of a whole product of T. */
            template<typename T>
            [[nodiscard]] Kernels::MatrixPolicyChoice policy_of(const ProductStepSubject& p)
            {
                return Kernels::ProductSteps::product_matrix_policy<T>(p.request(), false);
            }
        } // namespace

        TEST(Small_ProductMatrixPolicy, AHALFProductTakesThePolicyOfItsUnitAndImage)
        {
            EXPECT_EQ(policy_of<sycl::half>(half_product()).policy,
                      Kernels::K_MATRIX_POLICY_ID<Kernels::MatrixPolicies::NvptxMmaSm80>);
        }

        TEST(Small_ProductMatrixPolicy, AFloatProductTakesNone)
        {
            EXPECT_FALSE(policy_of<float>(half_product()).runs());
        }

        TEST(Small_ProductMatrixPolicy, AnOperandReadByElementTakesNone)
        {
            ProductStepSubject product = half_product();
            product.b.matrix_fragments = false;

            EXPECT_FALSE(policy_of<sycl::half>(product).runs());
        }
    } // namespace Test
} // namespace SushiBLAS
