/**************************************************************************/
/* band_brick.hpp                                                         */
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
 * @file band_brick.hpp
 * @brief Declares BandBrick, the matrix brick of a band op(X) read through BandAccess.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/band_access.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/access_capabilities.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Tells AccessBrick that a band row has one stride, adjacent when col is one.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<>
        struct AccessCapabilities<BandAccess>
        {
            static constexpr bool K_STRIDED = true; /**< A row advances by col every column. */

            /** @brief Returns whether consecutive columns of a row are adjacent in storage. */
            [[nodiscard]] static constexpr bool contiguous_rows(const BandAccess& a) noexcept
            {
                return a.col == 1;
            }

            /** @brief Returns whether consecutive rows of a column are adjacent in storage. */
            [[nodiscard]] static constexpr bool contiguous_columns(const BandAccess& a) noexcept
            {
                return a.row == 1;
            }

            /**
             * @brief Returns whether the band holds the upper triangle: it has no sub-diagonal.
             * @pre The band holds one triangle: lower or upper is zero.
             */
            [[nodiscard]] static constexpr bool stores_upper(const BandAccess& a) noexcept
            {
                return a.lower == 0;
            }
        };

        /** @brief Names the brick of a band op(X): each row's window is its stored band. */
        using BandBrick = AccessBrick<BandAccess>;
    } // namespace Kernels
} // namespace SushiBLAS
