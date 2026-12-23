/**************************************************************************/
/* test_tile_order.cpp                                                    */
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
 * @file test_tile_order.cpp
 * @brief Tests the order an operand is staged in and its lift into a type.
 * @author Mustafa Garip
 */

#include <utility>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::TileOrder;

            /** @brief Returns the orders visit_tile_orders hands its visitor as types. */
            [[nodiscard]] std::pair<TileOrder, TileOrder> visited(TileOrder a, TileOrder b)
            {
                return Kernels::visit_tile_orders(
                    a, b, [](auto orders)
                    { return std::pair(decltype(orders)::K_A, decltype(orders)::K_B); });
            }
        } // namespace

        TEST(Small_TileOrder, AnOperandWhoseKStepsAreAdjacentIsDepthContiguous)
        {
            EXPECT_EQ(Kernels::tile_order_of(Kernels::OperandAccess{64, 1, false}),
                      TileOrder::DepthContiguous);
        }

        TEST(Small_TileOrder, AnOperandWhoseEdgeElementsAreAdjacentIsEdgeContiguous)
        {
            EXPECT_EQ(Kernels::tile_order_of(Kernels::OperandAccess{1, 64, false}),
                      TileOrder::EdgeContiguous);
        }

        TEST(Small_TileOrder, TheVisitorReceivesBothOrdersInTheirPlaces)
        {
            constexpr TileOrder K_DEPTH = TileOrder::DepthContiguous;
            constexpr TileOrder K_EDGE = TileOrder::EdgeContiguous;

            EXPECT_EQ(visited(K_DEPTH, K_DEPTH), std::pair(K_DEPTH, K_DEPTH));
            EXPECT_EQ(visited(K_DEPTH, K_EDGE), std::pair(K_DEPTH, K_EDGE));
            EXPECT_EQ(visited(K_EDGE, K_DEPTH), std::pair(K_EDGE, K_DEPTH));
            EXPECT_EQ(visited(K_EDGE, K_EDGE), std::pair(K_EDGE, K_EDGE));
        }
    } // namespace Test
} // namespace SushiBLAS
