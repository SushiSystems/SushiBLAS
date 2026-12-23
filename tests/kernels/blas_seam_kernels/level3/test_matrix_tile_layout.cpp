/**************************************************************************/
/* test_matrix_tile_layout.cpp                                            */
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
 * @file test_matrix_tile_layout.cpp
 * @brief Tests that the staged HALF tiles hold every element once, inside their storage.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <set>
#include <utility>

#include <gtest/gtest.h>

#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::DepthPairLayout;
            using Kernels::K_MATRIX_CHUNK;
            using Kernels::K_MATRIX_TILE_DEPTH;
            using Kernels::K_MATRIX_TILE_ITEMS;
            using Kernels::MatrixPairShare;
            using Kernels::MatrixTileChunk;
            using Kernels::MatrixTilePair;
            using Kernels::MatrixTileShare;
            using Kernels::PackedPairLayout;
            using Kernels::PaddedTileLayout;
            using Kernels::SwizzledTileLayout;
            using Kernels::TileOrder;

            /// @brief The first elements of loads or pairs, as (e, k).
            using Elements = std::set<std::pair<int, int>>;

            /** @brief Returns the first elements of every load of a tile. */
            template<typename Share>
            [[nodiscard]] Elements loaded_chunks()
            {
                Elements seen;
                for (int item = 0; item < K_MATRIX_TILE_ITEMS; ++item)
                    for (int load = 0; load < Share::K_LOADS; ++load)
                    {
                        const MatrixTileChunk at = Share::chunk_of(item, load);
                        seen.emplace(at.e, at.k);
                    }
                return seen;
            }

            /** @brief Returns the first elements of an Edge x 32 tile cut in 16-byte loads. */
            [[nodiscard]] Elements chunks_of_tile(int edge, TileOrder order)
            {
                const int e_step = order == TileOrder::EdgeContiguous ? K_MATRIX_CHUNK : 1;
                const int k_step = order == TileOrder::DepthContiguous ? K_MATRIX_CHUNK : 1;
                Elements all;
                for (int e = 0; e < edge; e += e_step)
                    for (int k = 0; k < K_MATRIX_TILE_DEPTH; k += k_step)
                        all.emplace(e, k);
                return all;
            }

            /** @brief Returns the distinct whole chunks inside the storage of a tile layout. */
            template<typename Layout>
            [[nodiscard]] std::size_t stored_chunks()
            {
                std::set<int> offsets;
                for (int line = 0; line < Layout::Share::K_LINES; ++line)
                    for (int chunk = 0; chunk < Layout::Share::K_LINE_CHUNKS; ++chunk)
                    {
                        const int offset = Layout::offset_of(line, chunk);
                        if (offset >= 0 && offset % K_MATRIX_CHUNK == 0 &&
                            offset + K_MATRIX_CHUNK <= Layout::K_ELEMENTS)
                            offsets.insert(offset);
                    }
                return offsets.size();
            }

            /** @brief Returns the distinct whole pairs inside the storage of a pair layout. */
            template<typename Layout>
            [[nodiscard]] std::size_t stored_pairs(int edge)
            {
                std::set<int> offsets;
                for (int e = 0; e < edge; ++e)
                    for (int p = 0; p < K_MATRIX_TILE_DEPTH / 2; ++p)
                    {
                        const int offset = Layout::offset_of(e, p);
                        if (offset >= 0 && offset % 2 == 0 && offset + 2 <= Layout::K_ELEMENTS)
                            offsets.insert(offset);
                    }
                return offsets.size();
            }

            /** @brief Returns the (e, p) every load pair of a tile starts at. */
            template<int Edge>
            [[nodiscard]] Elements loaded_pairs()
            {
                using Share = MatrixPairShare<Edge>;
                Elements seen;
                for (int item = 0; item < K_MATRIX_TILE_ITEMS; ++item)
                    for (int turn = 0; turn < Share::K_LOAD_PAIRS; ++turn)
                    {
                        const MatrixTilePair at = Share::pair_of(item, turn);
                        if (at.e % K_MATRIX_CHUNK == 0 && at.e < Edge &&
                            at.p < K_MATRIX_TILE_DEPTH / 2)
                            seen.emplace(at.e, at.p);
                    }
                return seen;
            }

            /// @brief Names an edge length and an order as a type.
            template<int Edge, TileOrder Order>
            struct TileCase
            {
                static constexpr int K_EDGE = Edge;         /**< The edge length. */
                static constexpr TileOrder K_ORDER = Order; /**< The order. */
            };

            /// @brief The tiles the 128x64 and 64x64 blocks stage, in both orders.
            using TileCases = ::testing::Types<TileCase<128, TileOrder::DepthContiguous>,
                                               TileCase<128, TileOrder::EdgeContiguous>,
                                               TileCase<64, TileOrder::DepthContiguous>,
                                               TileCase<64, TileOrder::EdgeContiguous>>;
        } // namespace

        /// @brief Runs one edge length and order.
        template<typename Case>
        class Small_MatrixTileLayout : public ::testing::Test
        {
        };

        SB_TYPED_TEST_SUITE(Small_MatrixTileLayout, TileCases);

        /** @brief Tests that the work-items load every chunk of a tile and make no load twice. */
        TYPED_TEST(Small_MatrixTileLayout, TheWorkItemsLoadEveryChunkOnce)
        {
            using Share = MatrixTileShare<TypeParam::K_EDGE, TypeParam::K_ORDER>;

            const Elements expected = chunks_of_tile(TypeParam::K_EDGE, TypeParam::K_ORDER);
            EXPECT_EQ(loaded_chunks<Share>(), expected);
            EXPECT_EQ(static_cast<std::size_t>(K_MATRIX_TILE_ITEMS * Share::K_LOADS),
                      expected.size());
        }

        /** @brief Tests that the padded tile gives every chunk a place of its own. */
        TYPED_TEST(Small_MatrixTileLayout, ThePaddedTileGivesEveryChunkAPlaceOfItsOwn)
        {
            EXPECT_EQ((stored_chunks<PaddedTileLayout<TypeParam::K_EDGE, TypeParam::K_ORDER>>()),
                      chunks_of_tile(TypeParam::K_EDGE, TypeParam::K_ORDER).size());
        }

        /** @brief Tests that an element lies in the chunk that holds it. */
        TYPED_TEST(Small_MatrixTileLayout, AnElementLiesInThePaddedChunkThatHoldsIt)
        {
            using Layout = PaddedTileLayout<TypeParam::K_EDGE, TypeParam::K_ORDER>;
            constexpr bool K_DEPTH = TypeParam::K_ORDER == TileOrder::DepthContiguous;

            // Element (e, k) = (19, 27) is half 3 of chunk 3 of line 19, or of chunk 2 of line 27.
            EXPECT_EQ(Layout::element_of(19, 27),
                      K_DEPTH ? Layout::offset_of(19, 3) + 3 : Layout::offset_of(27, 2) + 3);
        }

        /** @brief Tests that the swizzled tile gives every chunk a place and wastes no byte. */
        TYPED_TEST(Small_MatrixTileLayout, TheSwizzledTileGivesEveryChunkAPlaceAndWastesNoByte)
        {
            using Layout = SwizzledTileLayout<TypeParam::K_EDGE, TypeParam::K_ORDER>;

            EXPECT_EQ(stored_chunks<Layout>(),
                      chunks_of_tile(TypeParam::K_EDGE, TypeParam::K_ORDER).size());
            EXPECT_EQ(Layout::K_ELEMENTS, TypeParam::K_EDGE * K_MATRIX_TILE_DEPTH);
        }

        /** @brief Tests that the pair layouts give every pair of K-steps a place of its own. */
        TYPED_TEST(Small_MatrixTileLayout, ThePairLayoutsGiveEveryPairAPlaceOfItsOwn)
        {
            constexpr int K_EDGE = TypeParam::K_EDGE;
            const std::size_t pairs = static_cast<std::size_t>(K_EDGE * K_MATRIX_TILE_DEPTH / 2);

            EXPECT_EQ(stored_pairs<DepthPairLayout<K_EDGE>>(K_EDGE), pairs);
            EXPECT_EQ(stored_pairs<PackedPairLayout<K_EDGE>>(K_EDGE), pairs);
        }

        /** @brief Tests that the load pairs of an edge-contiguous tile cover it once. */
        TYPED_TEST(Small_MatrixTileLayout, TheLoadPairsCoverAnEdgeContiguousTileOnce)
        {
            constexpr int K_EDGE = TypeParam::K_EDGE;
            const std::size_t expected =
                static_cast<std::size_t>(K_EDGE / K_MATRIX_CHUNK * K_MATRIX_TILE_DEPTH / 2);

            EXPECT_EQ(loaded_pairs<K_EDGE>().size(), expected);
            EXPECT_EQ(static_cast<std::size_t>(K_MATRIX_TILE_ITEMS *
                                               MatrixPairShare<K_EDGE>::K_LOAD_PAIRS),
                      expected);
        }

        /** @brief Tests that a load along the depth counts the K-steps before the end. */
        TEST(Small_MatrixTileRest, ALoadAlongTheDepthCountsTheKStepsBeforeTheEnd)
        {
            using Share = MatrixTileShare<128, TileOrder::DepthContiguous>;

            EXPECT_EQ(Share::rest_of(9, 24, 10, 27), 3);
            EXPECT_EQ(Share::rest_of(10, 24, 10, 27), 0);
        }

        /** @brief Tests that a load along the edge counts the elements before the edge. */
        TEST(Small_MatrixTileRest, ALoadAlongTheEdgeCountsTheElementsBeforeTheEdge)
        {
            using Share = MatrixTileShare<128, TileOrder::EdgeContiguous>;

            EXPECT_EQ(Share::rest_of(8, 26, 13, 27), 5);
            EXPECT_EQ(Share::rest_of(8, 27, 13, 27), 0);
        }

        /** @brief Tests that the packed layout puts the two K-steps of a column side by side. */
        TEST(Small_MatrixTilePacked, ThePackedLayoutPutsNeighbouringColumnsSideBySide)
        {
            using Layout = PackedPairLayout<64>;

            // A pair of K-steps is two halves, and a line holds 64 columns and 8 halves of padding.
            EXPECT_EQ(Layout::offset_of(1, 0) - Layout::offset_of(0, 0), 2);
            EXPECT_EQ(Layout::offset_of(0, 1) - Layout::offset_of(0, 0), 136);
        }
    } // namespace Test
} // namespace SushiBLAS
