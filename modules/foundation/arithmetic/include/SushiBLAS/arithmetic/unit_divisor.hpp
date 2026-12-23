/**************************************************************************/
/* unit_divisor.hpp                                                       */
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
 * @file unit_divisor.hpp
 * @brief Declares UnitDivisor, the divisor of a step whose diagonal is taken as one.
 * @author Mustafa Garip
 * @see modules/foundation/arithmetic/README.md
 */

#pragma once

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Stands where a PreparedDivisor does and returns every value as it came, since a
         *        division by a complex one would not keep an infinity or a negative zero.
         * @see modules/foundation/arithmetic/README.md
         */
        template<typename W>
        class UnitDivisor
        {
            public:
                /** @brief Holds whether refined() serves every value. */
                static constexpr bool K_COVERS_EVERY_VALUE = true;

                /** @brief Takes the place of a divisor; its value is not read. */
                explicit constexpr UnitDivisor(W = W(1)) noexcept
                {

                }

                /** @brief Returns @p value. */
                [[nodiscard]] constexpr W quotient(W value) const noexcept
                {
                    return value;
                }

                /** @brief Returns true: refined() serves every value. */
                [[nodiscard]] constexpr bool covers(W) const noexcept
                {
                    return true;
                }

                /** @brief Returns @p value. */
                [[nodiscard]] constexpr W refined(W value) const noexcept
                {
                    return value;
                }
        };
    } // namespace Kernels
} // namespace SushiBLAS
