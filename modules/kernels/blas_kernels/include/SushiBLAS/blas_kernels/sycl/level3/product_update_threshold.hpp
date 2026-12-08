/**************************************************************************/
/* product_update_threshold.hpp                                           */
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
 * @file product_update_threshold.hpp
 * @brief Declares when a block's trailing update runs as a matrix product.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the right-hand-side vectors from which a trailing update runs as a
             *        matrix product: the columns of the narrowest tile the product launches.
             * @see kernels/README.md
             */
            inline constexpr int64_t K_PRODUCT_UPDATE_VECTORS = 32;

            /**
             * @brief Tells whether a block's trailing update runs as a matrix product.
             * @param vectors Right-hand-side vectors of one batch entry: the columns of the product.
             * @param trailing Steps the update reaches: the rows of the product.
             * @param width Steps of the solved block: the depth of the product.
             * @return True when the vectors fill a tile's columns and the product is not empty.
             * @see kernels/README.md
             */
            [[nodiscard]] inline constexpr bool updates_by_product(int64_t vectors,
                                                                   int64_t trailing,
                                                                   int64_t width) noexcept
            {
                return vectors >= K_PRODUCT_UPDATE_VECTORS && trailing > 0 && width > 0;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
