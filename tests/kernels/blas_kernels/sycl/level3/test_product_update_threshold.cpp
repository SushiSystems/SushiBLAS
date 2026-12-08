/**************************************************************************/
/* test_product_update_threshold.cpp                                      */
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
 * @file test_product_update_threshold.cpp
 * @brief Tests when a block's trailing update runs as a matrix product.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/sycl/level3/product_update_threshold.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a trailing update and whether it is expected to run as a product. */
            struct ProductRow
            {
                int64_t vectors;  /**< Right-hand-side vectors of one batch entry. */
                int64_t trailing; /**< Steps the update reaches. */
                int64_t width;    /**< Steps of the solved block. */
                bool by_product;  /**< The expected answer. */
            };

            /// @brief Names a row after its vectors, its trailing steps and its width.
            [[nodiscard]] std::string product_row_name(
                const ::testing::TestParamInfo<ProductRow>& info)
            {
                return "Vectors" + std::to_string(static_cast<std::size_t>(info.param.vectors)) +
                       "Trailing" + std::to_string(static_cast<std::size_t>(info.param.trailing)) +
                       "Width" + std::to_string(static_cast<std::size_t>(info.param.width));
            }
        } // namespace

        /// @brief Asks whether a trailing update runs as a product, one update at a time.
        class Small_TriangularPlanProductUpdate : public ::testing::TestWithParam<ProductRow> {};

        /// @brief Tests that an update runs as a product only from K_PRODUCT_UPDATE_VECTORS vectors and when the product is not empty.
        TEST_P(Small_TriangularPlanProductUpdate, RunsAsAProductOnlyForAWideRightHandSide)
        {
            EXPECT_EQ(GetParam().by_product,
                      Kernels::SYCL::updates_by_product(GetParam().vectors, GetParam().trailing,
                                                        GetParam().width));
        }

        INSTANTIATE_TEST_SUITE_P(
            Updates, Small_TriangularPlanProductUpdate,
            ::testing::Values(ProductRow{1, 3968, 128, false}, ProductRow{8, 3968, 128, false},
                              ProductRow{Kernels::SYCL::K_PRODUCT_UPDATE_VECTORS - 1, 3968, 128,
                                         false},
                              ProductRow{Kernels::SYCL::K_PRODUCT_UPDATE_VECTORS, 3968, 128, true},
                              ProductRow{4096, 3968, 128, true}, ProductRow{4096, 1, 1, true},
                              ProductRow{4096, 0, 128, false}, ProductRow{4096, 3968, 0, false}),
            product_row_name);
    } // namespace Test
} // namespace SushiBLAS
