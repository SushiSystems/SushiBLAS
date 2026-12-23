/**************************************************************************/
/* prepared_divisor.hpp                                                   */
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
 * @file prepared_divisor.hpp
 * @brief Declares PreparedDivisor, which divides many values by one divisor without a division.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Divides values by one divisor, each quotient the bits divide(value, divisor)
         *        gives; this general form, for a complex W, calls divide.
         * @see modules/foundation/arithmetic/README.md
         */
        template<typename W, typename Enable = void>
        class PreparedDivisor
        {
            public:
                /** @brief Holds whether refined() serves every value, as it is quotient() here. */
                static constexpr bool K_COVERS_EVERY_VALUE = true;

                /** @brief Binds the divisor. */
                explicit constexpr PreparedDivisor(W divisor = W(1)) noexcept : divisor_(divisor)
                {

                }

                /** @brief Returns @p value divided by the divisor. */
                [[nodiscard]] constexpr W quotient(W value) const noexcept
                {
                    return divide(value, divisor_);
                }

                /** @brief Returns true: refined() gives the bits of divide for every value. */
                [[nodiscard]] constexpr bool covers(W) const noexcept
                {
                    return true;
                }

                /** @brief Returns quotient(@p value). */
                [[nodiscard]] constexpr W refined(W value) const noexcept
                {
                    return quotient(value);
                }

            private:
                /// @brief The divisor of every quotient.
                W divisor_;
        };

        /**
         * @brief Divides floating-point values by one divisor through its reciprocal, a product
         *        and two fused multiply-adds, and by divide where a step could leave the range.
         * @pre The device rounds a division to nearest, as the build's division flags ask.
         * @see modules/foundation/arithmetic/README.md
         */
        template<typename R>
        class PreparedDivisor<R, std::enable_if_t<std::is_floating_point_v<R>>>
        {
            public:
                /** @brief Holds whether refined() serves every value; here covers() tells. */
                static constexpr bool K_COVERS_EVERY_VALUE = false;

                /** @brief Binds the divisor and rounds its reciprocal. */
                explicit PreparedDivisor(R divisor = R(1)) noexcept
                    : divisor_(divisor), reciprocal_(R(1) / divisor), in_range_(in_range(divisor))
                {

                }

                /** @brief Returns @p value divided by the divisor, rounded to nearest. */
                [[nodiscard]] R quotient(R value) const noexcept
                {
                    return covers(value) ? refined(value) : R(divide(value, divisor_));
                }

                /** @brief Returns whether refined() gives @p value over the divisor to the bit. */
                [[nodiscard]] bool covers(R value) const noexcept
                {
                    const bool positive_zero = value == R(0) && !sycl::signbit(value);
                    return in_range_ && (in_range(value) || positive_zero);
                }

                /**
                 * @brief Returns @p value divided by the divisor without a division or a branch.
                 * @pre covers(value); any other value gives an unspecified result.
                 */
                [[nodiscard]] R refined(R value) const noexcept
                {
                    const R estimate = value * reciprocal_;
                    const R remainder = Detail::multiply_add(R(-estimate), divisor_, value);
                    return Detail::multiply_add(remainder, reciprocal_, estimate);
                }

            private:
                /// @brief Holds the least magnitude whose quotient and remainder stay normal.
                static constexpr R K_LEAST =
                    std::numeric_limits<R>::max_exponent <= 128 ? R(0x1p-60) : R(0x1p-400);

                /// @brief Holds the greatest magnitude whose quotient stays finite.
                static constexpr R K_GREATEST = R(1) / K_LEAST;

                /** @brief Returns whether @p value lies in the range; false for zero and NaN. */
                [[nodiscard]] static constexpr bool in_range(R value) noexcept
                {
                    const R magnitude = value < R(0) ? -value : value;
                    return magnitude >= K_LEAST && magnitude <= K_GREATEST;
                }

                /// @brief The divisor of every quotient.
                R divisor_;

                /// @brief One over the divisor, rounded to nearest.
                R reciprocal_;

                /// @brief Whether the divisor lies in the range.
                bool in_range_;
        };
    } // namespace Kernels
} // namespace SushiBLAS
