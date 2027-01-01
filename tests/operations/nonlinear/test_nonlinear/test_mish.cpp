/**************************************************************************/
/* test_mish.cpp                                                          */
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
 * @file test_mish.cpp
 * @brief Tests NonLinearOps::mish and mish_backward against fixed expected values.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        class Medium_MishTest : public SushiBLASTest
        {

        };

        TEST_F(Medium_MishTest, ForwardIsXTimesTheTanhOfItsSoftplus)
        {
            Tensor t = engine->create_tensor({4});
            fill_tensor(t, {-1.0f, 0.0f, 1.0f, 2.0f});

            NonLinearOps(recorder()).mish(t);
            recording->run().value();

            expect_tensor(t, {-0.303401f, 0.0f, 0.865098f, 1.943959f});
        }

        TEST_F(Medium_MishTest, BackwardIsTheGradientTimesTheSlope)
        {
            Tensor dy = engine->create_tensor({4});
            Tensor x = engine->create_tensor({4});
            Tensor dx = engine->create_tensor({4});
            fill_tensor(dy, {1.0f, 1.0f, 2.0f, 1.0f});
            fill_tensor(x, {-1.0f, 0.0f, 1.0f, 2.0f});
            fill_tensor(dx, {0.0f, 0.0f, 0.0f, 0.0f});

            NonLinearOps(recorder()).mish_backward(dy, x, dx);
            recording->run().value();

            expect_tensor(dx, {0.059217f, 0.6f, 2.098072f, 1.069318f});
        }
    } // namespace Test
} // namespace SushiBLAS
