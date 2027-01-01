/**************************************************************************/
/* mish.hpp                                                               */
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
 * @file mish.hpp
 * @brief Declares the Mish function and its slope, each from one exponential.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/arithmetic/device_math.hpp>

namespace SushiBLAS
{
    namespace Math
    {
        namespace Detail
        {
            /** @brief Holds `tanh(ln(1 + exp(x)))`, its distance from 1, and `1 / (1 + exp(-x))`. */
            template<typename T>
            struct MishTerms
            {
                T tangent;    /**< The hyperbolic tangent of the softplus. */
                T complement; /**< 1 - tangent, without the cancellation of the subtraction. */
                T sigmoid;    /**< The slope of the softplus. */
            };

            /**
             * @brief Returns the terms of @p x from `exp(-|x|)`, which never overflows.
             * @see modules/foundation/arithmetic/README.md
             */
            template<typename T>
            [[nodiscard]] inline MishTerms<T> mish_terms(T x) noexcept
            {
                const bool positive = x > T(0);
                const T decay = Math::exp(positive ? -x : x);
                const T numerator = positive ? T(1) + T(2) * decay : decay * (decay + T(2));
                const T rest = positive ? T(2) * decay * decay : T(2);
                const T denominator = numerator + rest;
                return MishTerms<T>{numerator / denominator, rest / denominator,
                                    (positive ? T(1) : decay) / (T(1) + decay)};
            }
        } // namespace Detail

        /**
         * @brief Returns `x * tanh(ln(1 + exp(x)))`.
         * @tparam T float or double; a caller widens a narrower type.
         */
        template<typename T>
        [[nodiscard]] inline T mish(T x) noexcept
        {
            return x * Detail::mish_terms(x).tangent;
        }

        /**
         * @brief Returns the derivative of mish at @p x.
         * @tparam T float or double; a caller widens a narrower type.
         */
        template<typename T>
        [[nodiscard]] inline T mish_slope(T x) noexcept
        {
            const Detail::MishTerms<T> terms = Detail::mish_terms(x);
            return terms.tangent +
                   x * terms.complement * (T(1) + terms.tangent) * terms.sigmoid;
        }
    } // namespace Math
} // namespace SushiBLAS
