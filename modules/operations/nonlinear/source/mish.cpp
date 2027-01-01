/**************************************************************************/
/* mish.cpp                                                               */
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
 * @file mish.cpp
 * @brief Defines NonLinearOps::mish and mish_backward, which record the Mish activation and its
 *        gradient.
 * @author Mustafa Garip
 */

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/mish.hpp>

#include <SushiBLAS/nonlinear/dispatch.hpp>
#include <SushiBLAS/nonlinear/nonlinear.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle NonLinearOps::mish(Tensor& t)
    {
        return Dispatch::execute_nonlinear_forward(
            recorder_, t, "math.nonlinear.mish", "math.nonlinear.mish"_op,
            [](auto x)
            {
                using T = decltype(x);
                return T(Math::mish(Kernels::Accumulator<T>(x)));
            });
    }

    TaskHandle NonLinearOps::mish_backward(const Tensor& dy, const Tensor& x, Tensor& dx)
    {
        return Dispatch::execute_nonlinear_backward(
            recorder_, dy, x, dx, "math.nonlinear.mish_backward",
            "math.nonlinear.mish_backward"_op,
            [](auto pdy, auto px)
            {
                using T = decltype(px);
                using W = Kernels::Accumulator<T>;
                return T(W(pdy) * Math::mish_slope(W(px)));
            });
    }
} // namespace SushiBLAS
