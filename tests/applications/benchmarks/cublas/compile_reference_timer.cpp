/**************************************************************************/
/* compile_reference_timer.cpp                                            */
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
 * @file compile_reference_timer.cpp
 * @brief Checks at compile time that a ReferenceTimer stays where its warmer points.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/cublas/README.md
 */

#include <reference_timer.hpp>

#include <type_traits>

namespace SushiBLAS::CublasReference
{
    static_assert(!std::is_copy_constructible_v<ReferenceTimer>, "the warmer holds its address");
    static_assert(!std::is_move_constructible_v<ReferenceTimer>, "the warmer holds its address");
    static_assert(as_factor(3) == 3.0, "a size is a factor without rounding");
} // namespace SushiBLAS::CublasReference
