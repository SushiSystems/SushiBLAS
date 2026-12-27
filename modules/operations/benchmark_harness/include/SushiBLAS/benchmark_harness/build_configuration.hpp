/**************************************************************************/
/* build_configuration.hpp                                                */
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
 * @file build_configuration.hpp
 * @brief Declares build_configuration_name, the configuration a benchmark program was compiled in.
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

namespace SushiBLAS
{
    namespace Bench
    {
        /** @brief Returns the name of the build configuration this program was compiled in. */
        [[nodiscard]] inline constexpr const char* build_configuration_name() noexcept
        {
#ifdef NDEBUG
            return "release";
#else
            return "debug";
#endif
        }
    } // namespace Bench
} // namespace SushiBLAS
