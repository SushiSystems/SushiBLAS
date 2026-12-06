/**************************************************************************/
/* mirrored_cursor.hpp                                                    */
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
 * @file mirrored_cursor.hpp
 * @brief Declares MirroredCursor, the pair of cursors that walks a row of a mirrored brick.
 * @author Mustafa Garip
 */

#pragma once

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds one cursor left of the diagonal and one right of it, each on the brick
         *        that reads that side of the row.
         * @tparam Cursor The cursor type of the stored brick.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Cursor>
        struct MirroredCursor
        {
            Cursor below{}; /**< Stands on a column left of the diagonal, at most i - 1. */
            Cursor above{}; /**< Stands on a column right of the diagonal, at least i + 1. */
        };
    } // namespace Kernels
} // namespace SushiBLAS
