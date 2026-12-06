/**************************************************************************/
/* non_zero_read.hpp                                                      */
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
 * @file non_zero_read.hpp
 * @brief Declares NonZeroRead, the element read LogicOps::all and LogicOps::any count with.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @struct NonZeroRead
         * @brief Reads element i of an input as 1 when it is non-zero, else 0.
         */
        template<typename T>
        struct NonZeroRead
        {
            /** @brief The input's first element. */
            const T* in;

            /** @brief Returns 1 when `in[i] != T(0)`, else 0. */
            [[nodiscard]] int64_t operator()(std::size_t i) const noexcept
            {
                return in[i] != T(0) ? int64_t{1} : int64_t{0};
            }
        };
    } // namespace Dispatch
} // namespace SushiBLAS
