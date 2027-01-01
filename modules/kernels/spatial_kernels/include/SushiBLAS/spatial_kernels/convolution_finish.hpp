/**************************************************************************/
/* convolution_finish.hpp                                                 */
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
 * @file convolution_finish.hpp
 * @brief Declares ConvolutionFinish, the bias and the activation a convolution ends with.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/device_math.hpp>
#include <SushiBLAS/arithmetic/mish.hpp>
#include <SushiBLAS/geometry/convolution_activation.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Adds the bias of a filter to each sum of a convolution and applies the
         *        activation, as the epilogue of the product that computes the sums.
         * @warning The bias must be device-accessible, outlive the launch and be a declared read.
         * @see modules/kernels/spatial_kernels/README.md
         */
        struct ConvolutionFinish
        {
            /** @brief One bias per filter, of the convolution's element type; null adds none. */
            const void* bias = nullptr;

            /** @brief What is applied after the bias. */
            Spatial::ConvolutionActivation activation;

            /** @brief Returns the output of filter @p filter from its sum, rounded to T once. */
            template<typename T>
            [[nodiscard]] T operator()(T sum, int64_t, int64_t filter) const noexcept
            {
                using W = Accumulator<T>;
                const W value = bias == nullptr
                                    ? W(sum)
                                    : W(sum) + W(static_cast<const T*>(bias)[filter]);
                switch (activation.kind)
                {
                    case Spatial::ActivationKind::LeakyReLU:
                        return T(value > W(0) ? value : value * W(activation.slope));
                    case Spatial::ActivationKind::SiLU:
                        return T(value / (W(1) + W(Math::exp(-value))));
                    case Spatial::ActivationKind::Mish:
                        return T(Math::mish(value));
                    case Spatial::ActivationKind::Identity:
                        break;
                }
                return T(value);
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
