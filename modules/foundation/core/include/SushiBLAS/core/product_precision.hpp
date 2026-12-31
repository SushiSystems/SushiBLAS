/**************************************************************************/
/* product_precision.hpp                                                  */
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
 * @file product_precision.hpp
 * @brief Declares ProductPrecision, how a FLOAT32 matrix product may round its factors.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Core
    {
        /**
         * @brief Names how a FLOAT32 matrix product may round its factors; the sums stay FLOAT32.
         * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
         */
        enum class ProductPrecision : std::uint8_t
        {
            Float32,      /**< Every factor keeps its 24 bits; the default. */
            TensorFloat32 /**< A device whose matrix units multiply FLOAT32 rounds each factor to
                               11 bits; any other device computes as Float32. */
        };
    } // namespace Core
} // namespace SushiBLAS
