/**************************************************************************/
/* tiled_operand_layout.hpp                                               */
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
 * @file tiled_operand_layout.hpp
 * @brief Declares which 16-byte runs each item of a SIMT tile stages and where they lie.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds the first unit of a run of four, inside a staged tile. */
        struct TiledRun
        {
            int e = 0; /**< Edge element. */
            int k = 0; /**< Depth unit. */
        };

        /**
         * @brief Cuts an Edge x Depth operand tile of 4-byte units into the runs of four each item
         *        loads; the tile holds a line of edge elements for each depth unit.
         * @tparam Edge A multiple of 4; @tparam Depth A multiple of 4.
         * @tparam Lead Units between two lines, a multiple of 4.
         * @tparam Items Work-items that share the loads.
         */
        template<int Edge, int Depth, int Lead, int Items>
        struct TiledOperandLayout
        {
            static_assert(Edge % 4 == 0 && Depth % 4 == 0 && Lead % 4 == 0 && Lead >= Edge,
                          "a tile is stored and read in fragments of four units");
            static_assert(Edge * Depth % (Items * 4) == 0,
                          "the items share the loads of a tile evenly");

            /** @brief Fragments of one stage. */
            static constexpr int K_FRAGMENTS = Depth * Lead / 4;

            /** @brief Runs one item loads. */
            static constexpr int K_LOADS = Edge * Depth / (Items * 4);

            /** @brief Edge elements of the tile. */
            static constexpr int K_EDGE = Edge;

            /** @brief Depth units of the tile. */
            static constexpr int K_DEPTH = Depth;

            /** @brief Fragments between two depth units. */
            static constexpr int K_STEP = Lead / 4;

            /**
             * @brief Returns the first unit of load @p load of item @p tid: a run along the edge of
             *        an edge-contiguous operand, along the depth of the other.
             */
            template<TileOrder Order>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr TiledRun run_of(
                int tid, int load) noexcept
            {
                const int v = tid + load * Items;
                if constexpr (Order == TileOrder::EdgeContiguous)
                    return TiledRun{(v % (Edge / 4)) * 4, v / (Edge / 4)};
                else
                    return TiledRun{v / (Depth / 4), (v % (Depth / 4)) * 4};
            }

            /** @brief Returns the fragment that holds unit (e, k). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int fragment_of(int e,
                                                                                  int k) noexcept
            {
                return k * K_STEP + (e >> 2);
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
