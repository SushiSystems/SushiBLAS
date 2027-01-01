/**************************************************************************/
/* convolution_activation.hpp                                             */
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
 * @file convolution_activation.hpp
 * @brief Declares ConvolutionActivation, what a convolution applies to each output it writes.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Spatial
    {
        /** @brief Names the function a convolution applies to an output before it is written. */
        enum class ActivationKind : std::uint8_t
        {
            Identity,  /**< The output as it is. */
            LeakyReLU, /**< `x` above zero, else `slope * x`; a slope of zero is ReLU. */
            SiLU,      /**< `x / (1 + exp(-x))`. */
            Mish       /**< `x * tanh(ln(1 + exp(x)))`. */
        };

        /** @brief Holds the function a convolution applies to each output, after the bias. */
        struct ConvolutionActivation
        {
            ActivationKind kind = ActivationKind::Identity; /**< The function. */
            float slope = 0.0f; /**< The slope below zero, read by LeakyReLU alone. */
        };
    } // namespace Spatial
} // namespace SushiBLAS
