/**************************************************************************/
/* gelu_erf.cpp                                                           */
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
 * @file gelu_erf.cpp
 * @brief Defines NonLinearOps::gelu_erf and NonLinearOps::gelu_erf_backward, which record the
 * exact gelu activation and its gradient.
 * @author Mustafa Garip
 */

#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/nonlinear/dispatch.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle NonLinearOps::gelu_erf(Tensor& t)
    {
        return Dispatch::execute_nonlinear_forward(
            recorder_, t, "math.nonlinear.gelu_erf", "math.nonlinear.gelu_erf"_op,
            [](auto x)
            {
                using T = decltype(x);
                return T(0.5) * x * (T(1) + Dispatch::safe_erf(x * T(0.7071067811865476)));
            });
    }

    TaskHandle NonLinearOps::gelu_erf_backward(const Tensor& dy, const Tensor& x, Tensor& dx)
    {
        return Dispatch::execute_nonlinear_backward(
            recorder_, dy, x, dx, "math.nonlinear.gelu_erf_backward",
            "math.nonlinear.gelu_erf_backward"_op,
            [](auto pdy, auto px)
            {
                using T = decltype(px);
                auto cdf = T(0.5) * (T(1) + Dispatch::safe_erf(px * T(0.7071067811865476)));
                auto pdf = T(0.3989422804014327) * Dispatch::safe_exp(T(-0.5) * px * px);
                return pdy * (cdf + px * pdf);
            });
    }
} // namespace SushiBLAS
