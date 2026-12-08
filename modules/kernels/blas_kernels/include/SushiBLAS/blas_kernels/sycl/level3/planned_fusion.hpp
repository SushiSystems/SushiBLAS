/**************************************************************************/
/* planned_fusion.hpp                                                     */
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
 * @file planned_fusion.hpp
 * @brief Defines PlannedFusion, the gate that asks the device plan whether a solve fuses its update.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/solve_launch.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Asks the device plan whether a one-vector solve fuses each block's solve with
             *        the update of the block before it.
             * @see kernels/README.md
             */
            struct PlannedFusion
            {
                /** @brief Returns fuses_vector_update for the solve's streams, blocks and widths. */
                [[nodiscard]] static bool fuses(const Device::Profile& profile, int64_t streams,
                                                int64_t blocks, int64_t width,
                                                std::size_t wide_bytes,
                                                std::size_t element_bytes) noexcept
                {
                    return fuses_vector_update(profile, streams, blocks, width, wide_bytes,
                                               element_bytes);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
