/**************************************************************************/
/* solve_profiles.hpp                                                     */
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
 * @file solve_profiles.hpp
 * @brief Gives the hand-built device profiles the solve plan tests share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/launch/device_policy.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Holds the compute units of the hand-built CPU profile.
        inline constexpr std::size_t K_CPU_COMPUTE_UNITS = 16;

        /// @brief Holds the compute units of the hand-built GPU profile.
        inline constexpr std::size_t K_GPU_COMPUTE_UNITS = 80;

        /// @brief Holds the local memory the hand-built profiles report unless told otherwise, in bytes.
        inline constexpr std::size_t K_GPU_LOCAL_BYTES = 49152;

        /** @brief Returns a GPU profile that reports local_bytes of local memory. */
        [[nodiscard]] inline Device::Profile gpu_with_local(std::size_t local_bytes) noexcept
        {
            Device::Profile profile;
            profile.is_cpu = false;
            profile.compute_units = K_GPU_COMPUTE_UNITS;
            profile.max_work_group_size = 1024;
            profile.sub_group_size = 32;
            profile.local_mem_bytes = local_bytes;
            return profile;
        }

        /** @brief Returns the CPU or the GPU profile with K_GPU_LOCAL_BYTES of local memory. */
        [[nodiscard]] inline Device::Profile local_profile(bool cpu) noexcept
        {
            if (!cpu)
                return gpu_with_local(K_GPU_LOCAL_BYTES);
            Device::Profile profile;
            profile.is_cpu = true;
            profile.compute_units = K_CPU_COMPUTE_UNITS;
            profile.local_mem_bytes = K_GPU_LOCAL_BYTES;
            return profile;
        }
    } // namespace Test
} // namespace SushiBLAS
