/**************************************************************************/
/* test_paired_tile.cpp                                                   */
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
 * @file test_paired_tile.cpp
 * @brief Tests that the items of a group stage every element of a HALF tile as pairs of K-steps.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_tile_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/half_chunk.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/paired_tile.hpp>

#include "support/poisoned_operand.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::DepthPairLayout;
            using Kernels::K_MATRIX_TILE_DEPTH;
            using Kernels::K_MATRIX_TILE_ITEMS;
            using Kernels::PackedPairLayout;
            using Kernels::TileOrder;
            using Kernels::SYCL::Detail::HalfChunk;
            using Kernels::SYCL::Detail::MatrixOperand;
            using Kernels::SYCL::Detail::PairedTile;

            /** @brief Names a tile, its edge and the order of its operand. */
            template<int Edge, TileOrder Order, typename PairLayout>
            struct PairedCase
            {
                using Tile = PairedTile<Edge, Order, PairLayout>; /**< The tile. */
                static constexpr int K_EDGE = Edge;               /**< Its edge elements. */
                static constexpr TileOrder K_ORDER = Order;       /**< The operand's order. */
            };

            /** @brief Returns the tile of @p Case after every item staged its share. */
            template<typename Case>
            [[nodiscard]] std::vector<float> staged_tile(const PoisonedOperand<sycl::half>& source,
                                                         int64_t edge0, int64_t edge_end,
                                                         int64_t k0, int64_t k_end)
            {
                using Tile = typename Case::Tile;
                using Layout = typename Tile::Layout;
                const MatrixOperand operand{source.elements().data(), source.access(), edge0,
                                            edge_end};
                std::vector<sycl::half> tile(static_cast<std::size_t>(Layout::K_ELEMENTS));
                for (int tid = 0; tid < K_MATRIX_TILE_ITEMS; ++tid)
                {
                    HalfChunk held[Tile::K_CHUNKS];
                    Tile::fetch(operand, k0, k_end, tid, held);
                    Tile::deposit(tile.data(), tid, held);
                }

                std::vector<float> values;
                for (int e = 0; e < Case::K_EDGE; ++e)
                    for (int k = 0; k < K_MATRIX_TILE_DEPTH; ++k)
                        values.push_back(static_cast<float>(
                            tile[static_cast<std::size_t>(Layout::offset_of(e, k / 2) + k % 2)]));
                return values;
            }
        } // namespace

        /** @brief Holds both pair layouts from operands of both orders. */
        template<typename Case>
        class Small_PairedTile : public ::testing::Test
        {

        };

        using PairedCases =
            ::testing::Types<PairedCase<64, TileOrder::DepthContiguous, DepthPairLayout<64>>,
                             PairedCase<64, TileOrder::EdgeContiguous, DepthPairLayout<64>>,
                             PairedCase<64, TileOrder::DepthContiguous, PackedPairLayout<64>>,
                             PairedCase<64, TileOrder::EdgeContiguous, PackedPairLayout<64>>,
                             PairedCase<128, TileOrder::DepthContiguous, DepthPairLayout<128>>,
                             PairedCase<128, TileOrder::EdgeContiguous, DepthPairLayout<128>>>;
        SB_TYPED_TEST_SUITE(Small_PairedTile, PairedCases);

        TYPED_TEST(Small_PairedTile, HoldsTheElementsOfAWholeTile)
        {
            const PoisonedOperand<sycl::half> source(TypeParam::K_ORDER, 256, 64, distinct_value);

            EXPECT_EQ(staged_tile<TypeParam>(source, 128, 256, 32, 64),
                      source.tile(128, 32, TypeParam::K_EDGE, K_MATRIX_TILE_DEPTH));
        }

        TYPED_TEST(Small_PairedTile, HoldsZerosPastBothExtentsOfTheOperand)
        {
            const PoisonedOperand<sycl::half> source(TypeParam::K_ORDER, 173, 53, distinct_value);

            EXPECT_EQ(staged_tile<TypeParam>(source, 128, 173, 32, 53),
                      source.tile(128, 32, TypeParam::K_EDGE, K_MATRIX_TILE_DEPTH));
        }
    } // namespace Test
} // namespace SushiBLAS
