/**************************************************************************/
/* test_poisson_params.cpp                                                */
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
 * @file test_poisson_params.cpp
 * @brief Tests the per-lambda constants of the Poisson draw on both sides of the PTRS threshold against hand-worked values.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/reference/poisson_params.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Poisson = Kernels::Reference::Random;
        } // namespace

        TEST(Small_PoissonParams, ThePtrsThresholdIsALambdaOfTen)
        {
            EXPECT_EQ(Poisson::K_POISSON_PTRS_MIN_LAMBDA, 10.0);
        }

        TEST(Small_PoissonParams, ALambdaBelowTheThresholdHoldsOnlyKnuthsStoppingProduct)
        {
            const Poisson::PoissonParams params = Poisson::make_poisson_params(3.0);

            // exp(-3) = 0.049787068367863944.
            EXPECT_DOUBLE_EQ(params.exp_neg_lambda, 0.049787068367863944);
            EXPECT_EQ(params.lambda, 3.0);
            EXPECT_EQ(params.log_lambda, 0.0);
            EXPECT_EQ(params.a, 0.0);
            EXPECT_EQ(params.b, 0.0);
            EXPECT_EQ(params.log_inv_alpha, 0.0);
            EXPECT_EQ(params.v_r, 0.0);
        }

        TEST(Small_PoissonParams, ALambdaJustBelowTheThresholdStillHoldsNoPtrsConstant)
        {
            const Poisson::PoissonParams params = Poisson::make_poisson_params(9.999999);

            EXPECT_EQ(params.b, 0.0);
        }

        TEST(Small_PoissonParams, ALambdaAtTheThresholdHoldsThePtrsConstants)
        {
            const Poisson::PoissonParams params = Poisson::make_poisson_params(10.0);

            // b = 0.931 + 2.53 * sqrt(10) = 8.931562480225999.
            EXPECT_DOUBLE_EQ(params.b, 8.931562480225999);
            EXPECT_DOUBLE_EQ(params.exp_neg_lambda, 4.5399929762484854e-05);
        }

        TEST(Small_PoissonParams, ALambdaOf25HoldsTheHandWorkedPtrsConstants)
        {
            const Poisson::PoissonParams params = Poisson::make_poisson_params(25.0);

            // sqrt(25) = 5: b = 0.931 + 2.53 * 5 = 13.581; a = -0.059 + 0.02483 * 13.581 = 0.27821623.
            EXPECT_DOUBLE_EQ(params.b, 13.581);
            EXPECT_DOUBLE_EQ(params.a, 0.27821623);
            // log(25) = 3.2188758248682006; log(1.1239 + 1.1328 / (b - 3.4)) = 0.21120544191410132.
            EXPECT_DOUBLE_EQ(params.log_lambda, 3.2188758248682006);
            EXPECT_DOUBLE_EQ(params.log_inv_alpha, 0.21120544191410132);
            // 0.9277 - 3.6224 / (b - 2) = 0.614911812451429.
            EXPECT_DOUBLE_EQ(params.v_r, 0.614911812451429);
        }

        TEST(Small_PoissonParams, ALambdaOfZeroStopsKnuthsProductAtOne)
        {
            const Poisson::PoissonParams params = Poisson::make_poisson_params(0.0);

            EXPECT_EQ(params.exp_neg_lambda, 1.0);
        }
    } // namespace Test
} // namespace SushiBLAS
