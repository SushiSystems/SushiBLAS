/**************************************************************************/
/* test_gelu_erf.cpp                                                      */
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
 * @file test_gelu_erf.cpp
 * @brief Tests NonLinearOps::gelu_erf and gelu_erf_backward against the error-function form,
 * evaluated on the host.
 * @author Mustafa Garip
 */

#include <cmath>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>
using namespace SushiBLAS::Test;

namespace
{
    /// @brief The inputs both tests evaluate GELU at.
    const std::vector<float> K_INPUTS{-2.0f, -1.0f, 0.0f, 1.0f, 2.0f};

    /// @brief Returns 0.5 * x * (1 + erf(x / sqrt(2))).
    double gelu_erf_on_the_host(double x)
    {
        return 0.5 * x * (1.0 + std::erf(x / std::sqrt(2.0)));
    }

    /// @brief Returns Phi(x) + x * phi(x), the derivative of gelu_erf_on_the_host.
    double gelu_erf_derivative_on_the_host(double x)
    {
        const double pdf = std::exp(-0.5 * x * x) / std::sqrt(2.0 * 3.141592653589793);
        return 0.5 * (1.0 + std::erf(x / std::sqrt(2.0))) + x * pdf;
    }

    /// @brief Returns f(x) in float for every input, f a host function of a double.
    template<typename Function>
    std::vector<float> on_the_host(Function f)
    {
        std::vector<float> values;
        for (const float x : K_INPUTS)
            values.push_back(static_cast<float>(f(static_cast<double>(x))));
        return values;
    }
} // namespace

class Medium_GELUErfTest : public SushiBLASTest {};

TEST_F(Medium_GELUErfTest, ForwardIsTheErrorFunctionForm)
{
    auto t = engine->create_tensor({5});
    fill_tensor(t, K_INPUTS);

    SushiBLAS::NonLinearOps(recorder()).gelu_erf(t);
    recording->run().value();

    expect_tensor(t, on_the_host(gelu_erf_on_the_host));
}

TEST_F(Medium_GELUErfTest, BackwardIsTheDerivativeTimesTheGradient)
{
    auto dy = engine->create_tensor({5});
    auto x = engine->create_tensor({5});
    auto dx = engine->create_tensor({5});

    fill_tensor(dy, {1.0f, 1.0f, 1.0f, 1.0f, 1.0f});
    fill_tensor(x, K_INPUTS);
    fill_tensor(dx, {0.0f, 0.0f, 0.0f, 0.0f, 0.0f});

    SushiBLAS::NonLinearOps(recorder()).gelu_erf_backward(dy, x, dx);
    recording->run().value();

    expect_tensor(dx, on_the_host(gelu_erf_derivative_on_the_host));
}
