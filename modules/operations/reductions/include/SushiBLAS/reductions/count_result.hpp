/**************************************************************************/
/* count_result.hpp                                                       */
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
 * @file count_result.hpp
 * @brief Declares CountResult, the result policy of a reduction that counts into an INT64 scalar.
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
         * @struct CountResult
         * @brief Names the result of a reduction that counts elements into an INT64 scalar.
         * @see modules/operations/reductions/README.md
         */
        struct CountResult
        {
            /** @brief Holds the element types served: HALF, FLOAT32 and FLOAT64. */
            static constexpr Domain K_DOMAIN = Domain::Real;

            /** @brief Holds the fewest elements the input may hold. */
            static constexpr int64_t K_MIN_ELEMENTS = 0;

            /** @brief Names the partial type: an INT64 count. */
            template<typename T>
            using Partial = int64_t;

            /** @brief Names the result's element type: INT64. */
            template<typename T>
            using Out = int64_t;

            /** @brief Returns the dtype the result must have: INT64. */
            [[nodiscard]] static Core::DataType result_dtype(Core::DataType) noexcept
            {
                return Core::DataType::Int64;
            }
        };
    } // namespace Dispatch
} // namespace SushiBLAS
