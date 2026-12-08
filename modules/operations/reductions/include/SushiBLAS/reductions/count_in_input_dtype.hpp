/**************************************************************************/
/* count_in_input_dtype.hpp                                               */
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
 * @file count_in_input_dtype.hpp
 * @brief Declares CountInInputDtype, the result policy of a count stored in the input dtype.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @struct CountInInputDtype
         * @brief Names the result of a counting reduction whose result is stored in the input's dtype.
         * @see modules/operations/reductions/README.md
         */
        struct CountInInputDtype
        {
            /** @brief Holds the element types served: real and integer, as a truth test needs. */
            static constexpr Domain K_DOMAIN = Domain::RealAndIntegral;

            /** @brief Holds the fewest elements the input may hold. */
            static constexpr int64_t K_MIN_ELEMENTS = 0;

            /** @brief Names the partial type: an INT64 count. */
            template<typename T>
            using Partial = int64_t;

            /** @brief Names the result's element type: T itself. */
            template<typename T>
            using Out = T;

            /** @brief Returns the dtype the result must have: the input's. */
            [[nodiscard]] static Core::DataType result_dtype(Core::DataType input) noexcept
            {
                return input;
            }
        };
    } // namespace Dispatch
} // namespace SushiBLAS
