/**************************************************************************/
/* access_capabilities.hpp                                                */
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
 * @file access_capabilities.hpp
 * @brief Declares AccessCapabilities, the trait that tells AccessBrick what one addressing allows.
 * @author Mustafa Garip
 */

#pragma once

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Names K_STRIDED, contiguous_rows(access) and contiguous_columns(access) for one
         *        addressing; each addressing a brick wraps specialises it beside its brick alias.
         * @tparam Access OperandAccess, BandAccess or PackedAccess.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Access>
        struct AccessCapabilities;
    } // namespace Kernels
} // namespace SushiBLAS
