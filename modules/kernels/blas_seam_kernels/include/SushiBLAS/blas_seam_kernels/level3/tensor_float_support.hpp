/**************************************************************************/
/* tensor_float_support.hpp                                               */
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
 * @file tensor_float_support.hpp
 * @brief Declares whether the SYCL implementation compiles FLOAT32 products of rounded factors.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <sycl/sycl.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Tells whether the implementation has the whole matrix extension, whose 11-bit
         *        element TensorFloatKernel multiplies.
         */
#if defined(SYCL_EXT_ONEAPI_MATRIX)
        inline constexpr bool K_COMPILES_TENSOR_FLOAT = true;
#else
        inline constexpr bool K_COMPILES_TENSOR_FLOAT = false;
#endif
    } // namespace Kernels
} // namespace SushiBLAS
