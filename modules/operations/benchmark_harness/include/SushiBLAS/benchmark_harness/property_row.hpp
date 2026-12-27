/**************************************************************************/
/* property_row.hpp                                                       */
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
 * @file property_row.hpp
 * @brief Declares PropertyRow, one measured property of a device as the result stream states it.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <vector>

namespace SushiBLAS
{
    namespace Bench
    {
        /** @brief Holds a rate or a time a device was measured at, at one element type or size. */
        struct PropertyRow
        {
            std::string name;                  /**< The property, such as "compute". */
            std::string unit;                  /**< Unit of the value. */
            double value = 0.0;                /**< The measured value. */
            std::optional<std::string> dtype;  /**< Element type, if any. */
            std::optional<std::uint64_t> size; /**< Bytes or the order it was measured at. */
            std::vector<double> samples;       /**< The value of each repetition. */
        };
    } // namespace Bench
} // namespace SushiBLAS
