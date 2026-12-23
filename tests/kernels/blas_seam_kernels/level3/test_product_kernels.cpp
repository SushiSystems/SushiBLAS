/**************************************************************************/
/* test_product_kernels.cpp                                               */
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
 * @file test_product_kernels.cpp
 * @brief Tests which kernels the types of a product rule out at compile time.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/product_kernels.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Names a store that declares it writes every block. */
            struct FullStore
            {
                /** @brief Every block of C is written. */
                static constexpr bool K_WRITES_EVERY_BLOCK = true;
            };

            /** @brief Names a store that declares nothing, as a triangle store. */
            struct SkippingStore
            {

            };

            /** @brief Names the kernels of a product of T over strided operands. */
            template<typename T, typename Store>
            using Allowed =
                Kernels::ProductKernels<T, Kernels::OperandAccess, Kernels::OperandAccess, Store>;
        } // namespace

        TEST(Small_ProductKernels, AStoreThatDeclaresNothingCompilesNoSlicedSplitOrMatrixKernel)
        {
            using Skipping = Allowed<sycl::half, SkippingStore>;

            EXPECT_FALSE(Skipping::K_DEPTH_SLICED);
            EXPECT_FALSE(Skipping::K_DEPTH_SPLIT);
            EXPECT_FALSE(Skipping::K_JOINT_MATRIX);
            EXPECT_FALSE(Skipping::store_traits().writes_every_block);
        }

        TEST(Small_ProductKernels, AFloatProductCompilesNoMatrixKernel)
        {
            using Full = Allowed<float, FullStore>;

            EXPECT_TRUE(Full::K_DEPTH_SLICED);
            EXPECT_TRUE(Full::K_DEPTH_SPLIT);
            EXPECT_FALSE(Full::K_JOINT_MATRIX);
        }

        TEST(Small_ProductKernels, AHALFProductOverStridedOperandsCompilesTheMatrixKernel)
        {
            EXPECT_TRUE((Allowed<sycl::half, FullStore>::K_JOINT_MATRIX));
        }
    } // namespace Test
} // namespace SushiBLAS
