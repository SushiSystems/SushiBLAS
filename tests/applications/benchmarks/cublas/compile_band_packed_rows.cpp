/**************************************************************************/
/* compile_band_packed_rows.cpp                                           */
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
 * @file compile_band_packed_rows.cpp
 * @brief Checks at compile time that the level 2 routines are timed through the signature of a family.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/cublas/README.md
 */

#include <band_packed_rows.hpp>

#include <cstdint>
#include <type_traits>
#include <vector>

namespace SushiBLAS::CublasReference
{
    static_assert(std::is_same_v<decltype(&time_band_packed_rows),
                                 void (*)(ReferenceTimer&, const std::vector<std::int64_t>&)>,
                  "main.cpp calls every family the same way");
} // namespace SushiBLAS::CublasReference
