/**************************************************************************/
/* dense_brick.hpp                                                        */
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
 * @file dense_brick.hpp
 * @brief Declares DenseBrick, the matrix brick of a dense op(X) read through OperandAccess.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/access_capabilities.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Tells AccessBrick that a dense row has one stride, adjacent when col is one.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<>
        struct AccessCapabilities<OperandAccess>
        {
            static constexpr bool K_STRIDED = true; /**< A row advances by col every column. */

            /** @brief Returns whether consecutive columns of a row are adjacent in storage. */
            [[nodiscard]] static constexpr bool contiguous_rows(const OperandAccess& a) noexcept
            {
                return a.col == 1;
            }

            /** @brief Returns whether consecutive rows of a column are adjacent in storage. */
            [[nodiscard]] static constexpr bool contiguous_columns(const OperandAccess& a) noexcept
            {
                return a.row == 1;
            }
        };

        /** @brief Names the brick of a dense op(X): every row's window is the whole row. */
        using DenseBrick = AccessBrick<OperandAccess>;
    } // namespace Kernels
} // namespace SushiBLAS
