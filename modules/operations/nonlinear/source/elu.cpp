/**************************************************************************/
/* elu.cpp                                                                */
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
 * @file elu.cpp
 * @brief Defines NonLinearOps::elu and NonLinearOps::elu_backward, which record the elu activation
 * and its gradient.
 * @author Mustafa Garip
 */

#include <SushiBLAS/functor_map/scalar_binding.hpp>

#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/nonlinear/dispatch.hpp>

namespace SushiBLAS 
{
    using namespace SushiRuntime::Literals;

    TaskHandle NonLinearOps::elu(Tensor& t, double alpha) 
    {
        return Dispatch::execute_nonlinear_forward(recorder_, t, "math.nonlinear.elu", "math.nonlinear.elu"_op,
            Dispatch::bind_scalars([](auto x, auto a) { return Dispatch::greater_than_zero(x) ? x : a * (Dispatch::safe_exp(x) - decltype(x)(1)); },
                                   Dispatch::ElementScalar(alpha)),
            {alpha});
    }

    TaskHandle NonLinearOps::elu_backward(const Tensor& dy, const Tensor& x, Tensor& dx, double alpha)
    {
        return Dispatch::execute_nonlinear_backward(recorder_, dy, x, dx, "math.nonlinear.elu_backward", "math.nonlinear.elu_backward"_op,
            Dispatch::bind_scalars([](auto pdy, auto px, auto a) { return pdy * (Dispatch::greater_than_zero(px) ? decltype(px)(1) : a * Dispatch::safe_exp(px)); },
                                   Dispatch::ElementScalar(alpha)),
            {alpha});
    }
} // namespace SushiBLAS
