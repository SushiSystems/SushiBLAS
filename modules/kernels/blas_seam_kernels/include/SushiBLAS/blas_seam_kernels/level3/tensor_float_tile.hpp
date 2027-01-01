/**************************************************************************/
/* tensor_float_tile.hpp                                                  */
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
 * @file tensor_float_tile.hpp
 * @brief Defines TensorFloatTile, a tile of the fast FLOAT32 kernel summed by the matrix units.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <utility>

#include <SushiBLAS/core/product_precision.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Names the tile of a shape whose factors are rounded to 11 bits.
         * @tparam ShapeT A GemmTileShape whose `K_FAST_FLOAT` holds.
         */
        template<typename ShapeT>
        struct TensorFloatTile : ShapeT
        {
            static_assert(ShapeT::K_FAST_FLOAT, "the matrix units sum the fast FLOAT32 tiles");

            /** @brief The same tile with factors of all 24 bits. */
            using Exact = ShapeT;

            /** @brief Whether the factors are rounded for the FLOAT32 matrix units. */
            static constexpr bool K_TENSOR_FLOAT = true;
        };

        /** @brief Hands a visitor a TensorFloatTile as visit_gemm_tile hands it a shape. */
        template<typename ShapeT>
        struct TensorFloatTag
        {
            /** @brief The tile. */
            using Shape = TensorFloatTile<ShapeT>;
        };

        /**
         * @brief Calls @p visitor with the tile a role compiles to for T, its factors rounded when
         *        @p precision says so, the fast FLOAT32 kernel runs the shape and
         *        K_COMPILES_TENSOR_FLOAT holds.
         * @return What the visitor returns, which must be one type for every tile.
         */
        template<typename T, typename Visitor>
        decltype(auto) visit_product_tile(GemmTileRole role,
                                          [[maybe_unused]] Core::ProductPrecision precision,
                                          Visitor&& visitor)
        {
            return visit_gemm_tile<T>(role, [&](auto tile)
            {
                using Shape = typename decltype(tile)::Shape;
                if constexpr (Shape::K_FAST_FLOAT && K_COMPILES_TENSOR_FLOAT)
                {
                    if (precision == Core::ProductPrecision::TensorFloat32)
                        return visitor(TensorFloatTag<Shape>{});
                }
                return visitor(tile);
            });
        }
    } // namespace Kernels
} // namespace SushiBLAS
