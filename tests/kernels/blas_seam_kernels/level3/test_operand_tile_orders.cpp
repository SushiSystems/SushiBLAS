/**************************************************************************/
/* test_operand_tile_orders.cpp                                           */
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
 * @file test_operand_tile_orders.cpp
 * @brief Tests the orders visit_operand_orders hands over for strided and gathered operands.
 * @author Mustafa Garip
 */

#include <utility>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gathered_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_tile_orders.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Names a brick whose type says that its runs lie along the columns. */
            struct ColumnBrick
            {

            };
        } // namespace
    } // namespace Test

    namespace Kernels
    {
        /** @brief Describes the brick of this file. */
        template<>
        struct GemmOperandTraits<Test::ColumnBrick>
            : GatheredOperandTraits<Test::ColumnBrick, OperandRuns::AlongColumns>
        {

        };
    } // namespace Kernels

    namespace Test
    {
        namespace
        {
            using Kernels::OperandAccess;
            using Kernels::TileOrder;
            using OrderPair = std::pair<TileOrder, TileOrder>;

            /** @brief Returns the orders two operands are visited with. */
            template<typename AccessA, typename AccessB>
            [[nodiscard]] OrderPair orders_of(const AccessA& a, const AccessB& b)
            {
                return Kernels::visit_operand_orders(a, b, [](auto orders)
                {
                    return OrderPair{decltype(orders)::K_A, decltype(orders)::K_B};
                });
            }
        } // namespace

        TEST(Small_OperandTileOrders, AStridedOperandHasTheOrderOfItsStrides)
        {
            EXPECT_EQ(orders_of(OperandAccess{64, 1}, OperandAccess{1, 64}),
                      OrderPair(TileOrder::DepthContiguous, TileOrder::EdgeContiguous));
        }

        TEST(Small_OperandTileOrders, AGatheredOperandHasTheOrderItsTypeNames)
        {
            EXPECT_EQ(orders_of(ColumnBrick{}, OperandAccess{64, 1}),
                      OrderPair(TileOrder::EdgeContiguous, TileOrder::DepthContiguous));
        }
    } // namespace Test
} // namespace SushiBLAS
