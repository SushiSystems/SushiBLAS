/**************************************************************************/
/* test_tensor_float_tile.cpp                                             */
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
 * @file test_tensor_float_tile.cpp
 * @brief Tests which tile a role and a precision give a product.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_tile.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Core::ProductPrecision;
            using Kernels::GemmTileRole;

            /** @brief Returns whether the tile a product of T visits rounds its factors. */
            template<typename T>
            [[nodiscard]] bool rounds(GemmTileRole role, ProductPrecision precision)
            {
                return Kernels::visit_product_tile<T>(role, precision, [](auto tile)
                {
                    return decltype(tile)::Shape::K_TENSOR_FLOAT;
                });
            }
        } // namespace

        TEST(Small_TensorFloatTile, AFastFloatShapeRoundsWhenThePrecisionSaysSo)
        {
            EXPECT_EQ(rounds<float>(GemmTileRole::Large, ProductPrecision::TensorFloat32),
                      Kernels::K_COMPILES_TENSOR_FLOAT);
            EXPECT_FALSE(rounds<float>(GemmTileRole::Large, ProductPrecision::Float32));
        }

        TEST(Small_TensorFloatTile, AShapeTheFastKernelDoesNotRunKeepsEveryBit)
        {
            EXPECT_FALSE(rounds<float>(GemmTileRole::Balanced, ProductPrecision::TensorFloat32));
            EXPECT_FALSE(rounds<double>(GemmTileRole::Large, ProductPrecision::TensorFloat32));
        }

        TEST(Small_TensorFloatTile, TheTileCoversTheBlockOfItsExactShape)
        {
            using Large = Kernels::GemmTile<float, GemmTileRole::Large>;
            using Rounded = Kernels::TensorFloatTile<Large>;

            EXPECT_EQ(Rounded::K_BLOCK_M, Large::K_BLOCK_M);
            EXPECT_EQ(Rounded::K_BLOCK_N, Large::K_BLOCK_N);
            EXPECT_EQ(Rounded::local_mem_bytes(), Large::local_mem_bytes());
        }
    } // namespace Test
} // namespace SushiBLAS
