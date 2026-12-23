/**************************************************************************/
/* tile_order.hpp                                                         */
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
 * @file tile_order.hpp
 * @brief Declares the axis along which the elements of a staged operand are adjacent.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Names the axis along which neighbouring elements of an operand are adjacent.
         *
         * An operand is read as (e, k): e runs along the edge of the block it spans, M for op(A)
         * and N for op(B), and k along the summed extent.
         */
        enum class TileOrder : std::uint8_t
        {
            DepthContiguous, /**< Neighbouring K-steps are adjacent. */
            EdgeContiguous   /**< Neighbouring edge elements are adjacent. */
        };

        /** @brief Returns the order of an operand addressed as (e, k). */
        [[nodiscard]] constexpr TileOrder tile_order_of(const OperandAccess& access) noexcept
        {
            return access.col == 1 ? TileOrder::DepthContiguous : TileOrder::EdgeContiguous;
        }

        /** @brief Carries the orders of both operands of a launch as a type. */
        template<TileOrder OrderA, TileOrder OrderB>
        struct TileOrders
        {
            static constexpr TileOrder K_A = OrderA; /**< The order of op(A). */
            static constexpr TileOrder K_B = OrderB; /**< The order of op(B). */
        };

        /** @brief Calls visitor with the TileOrders of two runtime orders. */
        template<typename Visitor>
        decltype(auto) visit_tile_orders(TileOrder a, TileOrder b, Visitor&& visitor)
        {
            constexpr TileOrder K_DEPTH = TileOrder::DepthContiguous;
            constexpr TileOrder K_EDGE = TileOrder::EdgeContiguous;
            if (a == K_DEPTH)
                return b == K_DEPTH ? visitor(TileOrders<K_DEPTH, K_DEPTH>{})
                                    : visitor(TileOrders<K_DEPTH, K_EDGE>{});
            return b == K_DEPTH ? visitor(TileOrders<K_EDGE, K_DEPTH>{})
                                : visitor(TileOrders<K_EDGE, K_EDGE>{});
        }
    } // namespace Kernels
} // namespace SushiBLAS
