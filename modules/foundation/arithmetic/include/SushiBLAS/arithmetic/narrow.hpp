/**************************************************************************/
/* narrow.hpp                                                             */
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
 * @file narrow.hpp
 * @brief Declares narrow, which rounds a host value to an element type as a device does.
 * @author Mustafa Garip
 */

#pragma once

#include <cmath>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Detail
        {
            /**
             * @brief Returns value rounded to the nearest HALF, ties to even, subnormals included.
             * @see modules/foundation/arithmetic/README.md
             */
            [[nodiscard]] inline sycl::half round_to_half(double value) noexcept
            {
                if (std::isnan(value))
                    return sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(0x7E00));

                const std::uint32_t sign = std::signbit(value) ? 0x8000u : 0u;
                const double magnitude = std::fabs(value);
                std::uint32_t bits = 0x7C00u;
                if (magnitude < 0x1p-14)
                    bits = static_cast<std::uint32_t>(std::nearbyint(magnitude * 0x1p24));
                else if (magnitude < 65520.0)
                {
                    int exponent = 0;
                    std::frexp(magnitude, &exponent);
                    const auto units = static_cast<std::uint32_t>(
                        std::nearbyint(std::ldexp(magnitude, 11 - exponent)));
                    // A carry to 2048 units lands on the next exponent with a zero mantissa.
                    bits = (static_cast<std::uint32_t>(exponent + 14) << 10) + (units - 1024u);
                }
                return sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(sign | bits));
            }
        } // namespace Detail

        /**
         * @brief Returns value converted to T, rounded to nearest even when T is HALF.
         * @see modules/foundation/arithmetic/README.md
         */
        template<typename T, typename U>
        [[nodiscard]] inline T narrow(const U& value) noexcept
        {
            if constexpr (std::is_same_v<T, sycl::half> && std::is_arithmetic_v<U>)
                return Detail::round_to_half(static_cast<double>(value));
            else
                return static_cast<T>(value);
        }
    } // namespace Kernels
} // namespace SushiBLAS
