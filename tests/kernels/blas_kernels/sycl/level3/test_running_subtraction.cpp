/**************************************************************************/
/* test_running_subtraction.cpp                                           */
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
 * @file test_running_subtraction.cpp
 * @brief Tests RunningSubtraction, the update every triangular solve subtracts its terms by.
 * @author Mustafa Garip
 */

#include <complex>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace SK = Kernels::SYCL;

        /// @brief Tests that the product enters the difference unrounded.
        TEST(Small_RunningSubtraction, ARealTermIsRoundedOnce)
        {
            // (1 + 2^-12)^2 is 1 + 2^-11 + 2^-24; rounded on its own it loses the last term.
            float sum = 0x1.002p+0F;

            SK::RunningSubtraction{}.subtract(sum, 0x1.001p+0F, 0x1.001p+0F);

            EXPECT_EQ(sum, -0x1p-24F);
        }

        /// @brief Tests that a complex term subtracts the complex product.
        TEST(Small_RunningSubtraction, AComplexTermSubtractsTheComplexProduct)
        {
            std::complex<double> sum(10.0, 20.0);

            SK::RunningSubtraction{}.subtract(sum, std::complex<double>(1.0, 2.0),
                                              std::complex<double>(3.0, 4.0));

            // (1 + 2i)(3 + 4i) is -5 + 10i.
            EXPECT_EQ(sum, std::complex<double>(15.0, 10.0));
        }
    } // namespace Test
} // namespace SushiBLAS
