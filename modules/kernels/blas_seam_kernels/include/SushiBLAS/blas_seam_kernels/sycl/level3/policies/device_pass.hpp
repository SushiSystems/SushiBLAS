/**************************************************************************/
/* device_pass.hpp                                                        */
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
 * @file device_pass.hpp
 * @brief Declares what the kernels read of the device the current compiler pass serves.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <limits>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Holds the CUDA architecture of an NVPTX pass, 860 for sm_86; else 0. */
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__)
                inline constexpr int K_PASS_CUDA_ARCH = __SYCL_CUDA_ARCH__;
#else
                inline constexpr int K_PASS_CUDA_ARCH = 0;
#endif

                /** @brief Holds the most K-steps the pass has registers to unroll in one lane. */
#if defined(__SYCL_DEVICE_ONLY__) && defined(__AMDGCN__)
                inline constexpr int K_PASS_MOST_UNROLL = 2;
#else
                inline constexpr int K_PASS_MOST_UNROLL = std::numeric_limits<int>::max();
#endif

                /**
                 * @brief Holds the sub-group width the pass lays its tiles out for: 64 on AMD CDNA,
                 *        32 elsewhere. A launch pinned to another width names it itself.
                 */
#if defined(__SYCL_DEVICE_ONLY__) && defined(__GFX9__)
                inline constexpr int K_PASS_TILE_LANES = 64;
#else
                inline constexpr int K_PASS_TILE_LANES = 32;
#endif

                /** @brief Holds whether the pass generates SPIR-V, which Intel devices run. */
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__SPIR__) || defined(__SPIRV__))
                inline constexpr bool K_PASS_IS_SPIRV = true;
#else
                inline constexpr bool K_PASS_IS_SPIRV = false;
#endif
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
