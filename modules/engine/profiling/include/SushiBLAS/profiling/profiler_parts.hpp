/**************************************************************************/
/* profiler_parts.hpp                                                     */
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
 * @file profiler_parts.hpp
 * @brief Declares SushiBLASProfilerParts and register_profiler_parts, the one way SushiBLAS joins a profiler registry.
 * @author Mustafa Garip
 * @see modules/engine/profiling/README.md
 */

#pragma once

#include <string>
#include <vector>
#include <string_view>

#include <SushiProfiler/registry/registry.hpp>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/profiling/blas_environment.hpp>

namespace SushiBLAS
{
    namespace Profiling
    {
        /**
         * @brief Owns what SushiBLAS adds to a SushiProfiler registry: its environment contributor.
         *
         * The registry holds the contributor by reference, so the caller keeps this object until
         * every session started with the registry has stopped. It is neither copyable nor
         * movable; register_profiler_parts returns it as a prvalue.
         * @see modules/engine/profiling/README.md
         */
        class SB_API SushiBLASProfilerParts final
        {
            public:
                /**
                 * @brief Adds the contributor to @p registry.
                 * @throws std::invalid_argument when @p registry already holds a SushiBLAS contributor.
                 */
                SushiBLASProfilerParts(SushiProfiler::Registry& registry,
                                       std::vector<DeviceFacts> devices,
                                       std::string ceilings_folder);

                SushiBLASProfilerParts(const SushiBLASProfilerParts&) = delete;
                SushiBLASProfilerParts& operator=(const SushiBLASProfilerParts&) = delete;
                SushiBLASProfilerParts(SushiBLASProfilerParts&&) = delete;
                SushiBLASProfilerParts& operator=(SushiBLASProfilerParts&&) = delete;
                ~SushiBLASProfilerParts() = default;

                /** @brief Returns the contributor the registry holds. */
                [[nodiscard]] const BlasEnvironment& environment() const noexcept
                {
                    return environment_;
                }

            private:
                /// @brief The contributor the registry refers to.
                BlasEnvironment environment_;
        };

        /**
         * @brief Adds SushiBLAS's parts to @p registry for the devices given.
         * @param ceilings_folder The folder that holds the `<device>.ceilings.json` files.
         * @throws std::invalid_argument when @p registry already holds a SushiBLAS contributor.
         */
        [[nodiscard]] SB_API SushiBLASProfilerParts register_profiler_parts(
            SushiProfiler::Registry& registry, std::vector<DeviceFacts> devices,
            std::string_view ceilings_folder);

        /**
         * @brief Adds SushiBLAS's parts to @p registry for every device of @p runtime, named as the
         *        runtime's own device source names its tracks.
         * @throws std::invalid_argument when @p registry already holds a SushiBLAS contributor.
         */
        [[nodiscard]] SB_API SushiBLASProfilerParts register_profiler_parts(
            SushiProfiler::Registry& registry, const SushiRuntime::Runtime& runtime,
            std::string_view ceilings_folder);
    } // namespace Profiling
} // namespace SushiBLAS
