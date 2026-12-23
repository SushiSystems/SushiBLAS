/**************************************************************************/
/* matrix_tile_layout.hpp                                                 */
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
 * @file matrix_tile_layout.hpp
 * @brief Declares where the HALF tiles of a matrix-unit kernel lie in local memory.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds the K-steps of one staged tile. */
        inline constexpr int K_MATRIX_TILE_DEPTH = 32;

        /** @brief Holds the work-items that share the loads of one staged tile. */
        inline constexpr int K_MATRIX_TILE_ITEMS = 128;

        /** @brief Holds the halves of one 16-byte load, a chunk. */
        inline constexpr int K_MATRIX_CHUNK = 8;

        /** @brief Holds one chunk of a tile: its line, its place on it and its first element. */
        struct MatrixTileChunk
        {
            int line = 0;  /**< The line along which the chunk's elements are adjacent. */
            int chunk = 0; /**< The chunk's index on that line. */
            int e = 0;     /**< Edge element of its first half. */
            int k = 0;     /**< K-step of its first half. */
        };

        /**
         * @brief Cuts an Edge x 32 tile into the 16-byte loads each of 128 work-items makes.
         * @tparam Edge A multiple of 32; @tparam Order The order of the operand in memory.
         */
        template<int Edge, TileOrder Order>
        struct MatrixTileShare
        {
            static_assert(Edge > 0 && Edge % 32 == 0, "work-items share a tile in whole loads");

            /** @brief The order of the operand in memory. */
            static constexpr TileOrder K_ORDER = Order;

            /** @brief Whether neighbouring K-steps are adjacent. */
            static constexpr bool K_DEPTH = Order == TileOrder::DepthContiguous;

            /** @brief Lines of the tile. */
            static constexpr int K_LINES = K_DEPTH ? Edge : K_MATRIX_TILE_DEPTH;

            /** @brief Chunks of one line. */
            static constexpr int K_LINE_CHUNKS =
                (K_DEPTH ? K_MATRIX_TILE_DEPTH : Edge) / K_MATRIX_CHUNK;

            /** @brief Loads one work-item makes. */
            static constexpr int K_LOADS = K_LINES * K_LINE_CHUNKS / K_MATRIX_TILE_ITEMS;

            /** @brief Returns the chunk that load @p load of work-item @p item reads. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr MatrixTileChunk chunk_of(
                int item, int load) noexcept
            {
                const unsigned flat = static_cast<unsigned>(item + load * K_MATRIX_TILE_ITEMS);
                const int line = static_cast<int>(flat / static_cast<unsigned>(K_LINE_CHUNKS));
                const int chunk = static_cast<int>(flat % static_cast<unsigned>(K_LINE_CHUNKS));
                return K_DEPTH ? MatrixTileChunk{line, chunk, line, chunk * K_MATRIX_CHUNK}
                               : MatrixTileChunk{line, chunk, chunk * K_MATRIX_CHUNK, line};
            }

            /**
             * @brief Returns how many halves from element (e, k) on lie before the edges of the
             *        operand, along the axis a load runs; 0 or less when the load reads none.
             */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int64_t rest_of(
                int64_t e, int64_t k, int64_t e_end, int64_t k_end) noexcept
            {
                if constexpr (K_DEPTH)
                    return e < e_end ? k_end - k : 0;
                else
                    return k < k_end ? e_end - e : 0;
            }
        };

        /**
         * @brief Lays a tile out as its operand lies, each line followed by 16 bytes of padding
         *        that spread the lines over the banks.
         */
        template<int Edge, TileOrder Order>
        struct PaddedTileLayout
        {
            using Share = MatrixTileShare<Edge, Order>; /**< The loads that fill the tile. */

            /** @brief Halves between two lines. */
            static constexpr int K_STRIDE = (Share::K_LINE_CHUNKS + 1) * K_MATRIX_CHUNK;

            /** @brief Halves of the tile. */
            static constexpr int K_ELEMENTS = Share::K_LINES * K_STRIDE;

            /** @brief Returns the offset of a chunk. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int offset_of(int line,
                                                                                int chunk) noexcept
            {
                return line * K_STRIDE + chunk * K_MATRIX_CHUNK;
            }

            /** @brief Returns the offset of element (e, k). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int element_of(int e,
                                                                                 int k) noexcept
            {
                return Share::K_DEPTH ? e * K_STRIDE + k : k * K_STRIDE + e;
            }
        };

        /**
         * @brief Lays a tile out as its operand lies, without padding; the chunks of a line are
         *        permuted by XOR so that the lanes of one load meet different banks.
         */
        template<int Edge, TileOrder Order>
        struct SwizzledTileLayout
        {
            using Share = MatrixTileShare<Edge, Order>; /**< The loads that fill the tile. */

            static_assert((Share::K_LINE_CHUNKS & (Share::K_LINE_CHUNKS - 1)) == 0,
                          "an XOR permutes the chunks of a line only when they are a power of two");

            /** @brief Halves between two lines. */
            static constexpr int K_STRIDE = Share::K_LINE_CHUNKS * K_MATRIX_CHUNK;

            /** @brief Halves of the tile. */
            static constexpr int K_ELEMENTS = Share::K_LINES * K_STRIDE;

            /** @brief Returns the offset of a chunk. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int offset_of(int line,
                                                                                int chunk) noexcept
            {
                const int swizzled =
                    Share::K_LINE_CHUNKS == 4 ? chunk ^ ((line >> 1) & 3) : chunk ^ (line & 7);
                return line * K_STRIDE + swizzled * K_MATRIX_CHUNK;
            }
        };

        /** @brief Names K-steps 2p and 2p + 1 of edge element e. */
        struct MatrixTilePair
        {
            int e = 0; /**< Edge element. */
            int p = 0; /**< Pair of K-steps. */
        };

        /**
         * @brief Cuts an edge-contiguous Edge x 32 tile into pairs of 16-byte loads: 8 edge
         *        elements at K-step 2p and the same 8 at 2p + 1.
         */
        template<int Edge>
        struct MatrixPairShare
        {
            static_assert(Edge > 0 && Edge % 64 == 0, "work-items share a tile in whole pairs");

            /** @brief Chunks of one K-step. */
            static constexpr int K_LINE_CHUNKS = Edge / K_MATRIX_CHUNK;

            /** @brief Pairs of loads one work-item makes. */
            static constexpr int K_LOAD_PAIRS =
                K_LINE_CHUNKS * (K_MATRIX_TILE_DEPTH / 2) / K_MATRIX_TILE_ITEMS;

            /** @brief Returns the first element of load pair @p turn of work-item @p item. */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr MatrixTilePair pair_of(
                int item, int turn) noexcept
            {
                const unsigned flat = static_cast<unsigned>(item + turn * K_MATRIX_TILE_ITEMS);
                const unsigned chunks = static_cast<unsigned>(K_LINE_CHUNKS);
                return MatrixTilePair{static_cast<int>(flat % chunks) * K_MATRIX_CHUNK,
                                      static_cast<int>(flat / chunks)};
            }
        };

        /** @brief Lays pairs of K-steps out with neighbouring K-steps adjacent. */
        template<int Edge>
        struct DepthPairLayout
        {
            /** @brief Whether the pairs of one edge element are adjacent. */
            static constexpr bool K_DEPTH = true;

            /** @brief Halves between two edge elements. */
            static constexpr int K_STRIDE = K_MATRIX_TILE_DEPTH + K_MATRIX_CHUNK;

            /** @brief Halves of the tile. */
            static constexpr int K_ELEMENTS = Edge * K_STRIDE;

            /** @brief Returns the offset of the pair (e, p). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int offset_of(int e,
                                                                                int p) noexcept
            {
                return e * K_STRIDE + 2 * p;
            }
        };

        /**
         * @brief Lays pairs of K-steps out with neighbouring edge elements adjacent, the packed
         *        (VNNI) order of a DPAS second operand.
         */
        template<int Edge>
        struct PackedPairLayout
        {
            /** @brief Whether the pairs of one edge element are adjacent. */
            static constexpr bool K_DEPTH = false;

            /** @brief Halves between two pairs of K-steps. */
            static constexpr int K_STRIDE = 2 * Edge + K_MATRIX_CHUNK;

            /** @brief Halves of the tile. */
            static constexpr int K_ELEMENTS = (K_MATRIX_TILE_DEPTH / 2) * K_STRIDE;

            /** @brief Returns the offset of the pair (e, p). */
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static constexpr int offset_of(int e,
                                                                                int p) noexcept
            {
                return p * K_STRIDE + 2 * e;
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
