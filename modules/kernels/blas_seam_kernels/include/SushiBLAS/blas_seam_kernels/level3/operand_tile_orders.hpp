/**************************************************************************/
/* operand_tile_orders.hpp                                                */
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
 * @file operand_tile_orders.hpp
 * @brief Declares visit_operand_orders, which hands a launch the orders of its operands as a type.
 * @author Mustafa Garip
 */

#pragma once

#include <utility>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Carries the order of one operand as a type. */
        template<TileOrder Order>
        struct TileOrderTag
        {
            static constexpr TileOrder K_ORDER = Order; /**< The order. */
        };

        /**
         * @brief Calls @p visitor with the TileOrderTag of an operand read as (edge, k); an access
         *        whose type names the axis of its runs gives one tag and compiles no other.
         * @return What the visitor returns, which must be one type for both orders.
         */
        template<typename Access, typename Visitor>
        decltype(auto) visit_operand_order(const Access& access, Visitor&& visitor)
        {
            constexpr OperandRuns K_RUNS = GemmOperandTraits<Access>::K_RUNS;
            static_assert(K_RUNS != OperandRuns::None, "an operand without runs has no order");
            if constexpr (K_RUNS == OperandRuns::AlongRows)
                return visitor(TileOrderTag<TileOrder::DepthContiguous>{});
            else if constexpr (K_RUNS == OperandRuns::AlongColumns)
                return visitor(TileOrderTag<TileOrder::EdgeContiguous>{});
            else
                return GemmOperandTraits<Access>::rows_contiguous(access)
                           ? visitor(TileOrderTag<TileOrder::DepthContiguous>{})
                           : visitor(TileOrderTag<TileOrder::EdgeContiguous>{});
        }

        /**
         * @brief Calls @p visitor with the TileOrders of op(A) and of op(B) transposed.
         * @return What the visitor returns, which must be one type for every pair.
         */
        template<typename AccessA, typename AccessB, typename Visitor>
        decltype(auto) visit_operand_orders(const AccessA& a, const AccessB& b, Visitor&& visitor)
        {
            return visit_operand_order(a, [&](auto order_a)
            {
                return visit_operand_order(b, [&](auto order_b)
                {
                    return visitor(TileOrders<decltype(order_a)::K_ORDER,
                                              decltype(order_b)::K_ORDER>{});
                });
            });
        }
    } // namespace Kernels
} // namespace SushiBLAS
