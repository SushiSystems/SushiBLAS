/**************************************************************************/
/* packed_brick.hpp                                                       */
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
 * @file packed_brick.hpp
 * @brief Declares PackedBrick, the matrix brick of a packed op(X) read through PackedAccess.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/access_capabilities.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Tells AccessBrick that a packed row has no single stride: packed by columns,
         *        its step grows by one every column.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<>
        struct AccessCapabilities<PackedAccess>
        {
            static constexpr bool K_STRIDED = false; /**< A row packed by columns has a slope. */

            /** @brief Returns whether consecutive columns of a row are adjacent in storage. */
            [[nodiscard]] static constexpr bool contiguous_rows(const PackedAccess& a) noexcept
            {
                return a.by_rows;
            }

            /** @brief Returns whether consecutive rows of a column are adjacent in storage. */
            [[nodiscard]] static constexpr bool contiguous_columns(const PackedAccess& a) noexcept
            {
                return !a.by_rows;
            }

            /** @brief Returns whether the packed triangle of op(X) is the upper one. */
            [[nodiscard]] static constexpr bool stores_upper(const PackedAccess& a) noexcept
            {
                return a.is_upper();
            }
        };

        /** @brief Names the brick of a packed op(X): each row's window is its stored triangle. */
        using PackedBrick = AccessBrick<PackedAccess>;
    } // namespace Kernels
} // namespace SushiBLAS
