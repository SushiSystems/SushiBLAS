/**************************************************************************/
/* compile_build_configuration.cpp                                        */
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
 * @file compile_build_configuration.cpp
 * @brief Checks the name each build configuration gives itself.
 * @author Mustafa Garip
 * @see tests/operations/benchmark_harness/README.md
 */

#include <string_view>

#include <SushiBLAS/benchmark_harness/build_configuration.hpp>

namespace SushiBLAS
{
    namespace Test
    {
#ifdef NDEBUG
        static_assert(std::string_view(Bench::build_configuration_name()) == "release");
#else
        static_assert(std::string_view(Bench::build_configuration_name()) == "debug");
#endif
    } // namespace Test
} // namespace SushiBLAS
