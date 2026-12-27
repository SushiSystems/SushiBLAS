/**************************************************************************/
/* host_clock.hpp                                                         */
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
 * @file host_clock.hpp
 * @brief Declares host_nanoseconds, the time a piece of work takes on the host clock.
 * @author Mustafa Garip
 * @see applications/benchmarks/device_ceilings/README.md
 */

#pragma once

#include <chrono>
#include <cstdint>

namespace SushiBLAS
{
    namespace Ceilings
    {
        /** @brief Names a clock of the host: a function that returns the time of its call. */
        using HostClock = std::chrono::steady_clock::time_point (*)();

        /** @brief Returns the nanoseconds @p work takes on @p now, the steady clock by default. */
        template<typename Work>
        [[nodiscard]] std::uint64_t host_nanoseconds(Work work,
                                                     HostClock now = &std::chrono::steady_clock::now)
        {
            const auto start = now();
            work();
            const auto elapsed = now() - start;
            return static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
        }
    } // namespace Ceilings
} // namespace SushiBLAS
