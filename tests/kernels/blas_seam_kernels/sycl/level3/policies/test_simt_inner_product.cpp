/**************************************************************************/
/* test_simt_inner_product.cpp                                            */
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
 * @file test_simt_inner_product.cpp
 * @brief Tests that one K-step of a FLOAT32 block adds the outer product of its two lines.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/simt_inner_product.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_FmaInnerProduct, AddsTheOuterProductToTheSums)
        {
            float sums[2][3] = {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}};
            const float a[2] = {2.0f, 3.0f};
            const float b[3] = {1.0f, 10.0f, 100.0f};

            Kernels::SYCL::Detail::FmaInnerProduct::add(sums, a, b);

            const std::vector<float> got(&sums[0][0], &sums[0][0] + 6);
            EXPECT_EQ(got, (std::vector<float>{3.0f, 22.0f, 203.0f, 7.0f, 35.0f, 306.0f}));
        }
    } // namespace Test
} // namespace SushiBLAS
