/**************************************************************************/
/* compile_profiler_parts.cpp                                             */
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
 * @file compile_profiler_parts.cpp
 * @brief Checks at compile time that profiler_parts.hpp alone declares the contributor of the profiler registry; the build compiles it and no test runner lists it.
 * @author Mustafa Garip
 * @see tests/engine/profiling/README.md
 */

#include <SushiBLAS/profiling/profiler_parts.hpp>

#include <type_traits>

namespace SushiBLAS
{
    static_assert(std::is_class_v<Profiling::SushiBLASProfilerParts>, "the header declares the contributor");
} // namespace SushiBLAS
