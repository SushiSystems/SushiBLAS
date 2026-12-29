/**************************************************************************/
/* row_families.hpp                                                       */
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
 * @file row_families.hpp
 * @brief Declares the families of rows cublas_reference times, and finds one by its name.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <stdexcept>
#include <string>
#include <vector>

#include "band_packed_rows.hpp"
#include "complex_rows.hpp"
#include "gemm_rows.hpp"
#include "level1_rows.hpp"
#include "reference_timer.hpp"
#include "triangular_rows.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Holds the rows of one SushiBLAS program: its name, its sizes and what times them. */
    struct RowFamily
    {
        const char* name;                             /**< The name `sb bench` takes for the program. */
        std::vector<std::int64_t> (*default_sizes)(); /**< Returns the sizes when none is given. */
        void (*time_rows)(ReferenceTimer&, const std::vector<std::int64_t>&); /**< Times the rows. */
    };

    /** @brief Every family, in the order they run. */
    inline constexpr RowFamily K_ROW_FAMILIES[] = {
        {"gemm", &gemm_sizes, &time_gemm_rows},
        {"level1", &level1_sizes, &time_level1_rows},
        {"band_packed", &band_packed_sizes, &time_band_packed_rows},
        {"triangular", &triangular_sizes, &time_triangular_rows},
        {"blas_complex", &complex_sizes, &time_complex_rows}};

    /**
     * @brief Returns the family of a name.
     * @throws std::invalid_argument, listing every name, when none has it.
     */
    [[nodiscard]] inline const RowFamily& family_named(const std::string& name)
    {
        std::string known;
        for (const RowFamily& family : K_ROW_FAMILIES)
        {
            if (name == family.name)
                return family;
            known += std::string(" ") + family.name;
        }
        throw std::invalid_argument("no family is named '" + name + "'; there are" + known);
    }
} // namespace SushiBLAS::CublasReference
