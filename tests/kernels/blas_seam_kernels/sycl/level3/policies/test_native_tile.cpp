/**************************************************************************/
/* test_native_tile.cpp                                                   */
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
 * @file test_native_tile.cpp
 * @brief Tests that the items of a group stage every element of a HALF tile in its operand's order.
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
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/native_tile.hpp>

#include "support/poisoned_operand.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::K_MATRIX_CHUNK;
            using Kernels::K_MATRIX_TILE_DEPTH;
            using Kernels::K_MATRIX_TILE_ITEMS;
            using Kernels::TileOrder;
            using Kernels::SYCL::Detail::HalfChunk;
            using Kernels::SYCL::Detail::MatrixOperand;
            using Kernels::SYCL::Detail::NativeTile;

            /// @brief Edge elements of a tile.
            constexpr int K_EDGE = 64;

            /** @brief Returns the tile @p Layout holds after every item staged its share. */
            template<typename Layout>
            [[nodiscard]] std::vector<float> staged_tile(const PoisonedOperand<sycl::half>& source,
                                                         int64_t edge0, int64_t edge_end,
                                                         int64_t k0, int64_t k_end)
            {
                using Tile = NativeTile<Layout>;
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
                for (int e = 0; e < K_EDGE; ++e)
                    for (int k = 0; k < K_MATRIX_TILE_DEPTH; ++k)
                    {
                        const int line = Layout::Share::K_DEPTH ? e : k;
                        const int along = Layout::Share::K_DEPTH ? k : e;
                        const auto offset = static_cast<std::size_t>(
                            Layout::offset_of(line, along / K_MATRIX_CHUNK) +
                            along % K_MATRIX_CHUNK);
                        values.push_back(static_cast<float>(tile[offset]));
                    }
                return values;
            }
        } // namespace

        /** @brief Holds the layouts a tile is staged into without conversion. */
        template<typename Layout>
        class Small_NativeTile : public ::testing::Test
        {

        };

        using NativeLayouts =
            ::testing::Types<Kernels::PaddedTileLayout<K_EDGE, TileOrder::DepthContiguous>,
                             Kernels::PaddedTileLayout<K_EDGE, TileOrder::EdgeContiguous>,
                             Kernels::SwizzledTileLayout<K_EDGE, TileOrder::DepthContiguous>,
                             Kernels::SwizzledTileLayout<K_EDGE, TileOrder::EdgeContiguous>>;
        SB_TYPED_TEST_SUITE(Small_NativeTile, NativeLayouts);

        TYPED_TEST(Small_NativeTile, HoldsTheElementsOfAWholeTile)
        {
            const PoisonedOperand<sycl::half> source(TypeParam::Share::K_ORDER, 128, 64,
                                                     distinct_value);

            EXPECT_EQ(staged_tile<TypeParam>(source, 64, 128, 32, 64),
                      source.tile(64, 32, K_EDGE, K_MATRIX_TILE_DEPTH));
        }

        TYPED_TEST(Small_NativeTile, HoldsZerosPastBothExtentsOfTheOperand)
        {
            const PoisonedOperand<sycl::half> source(TypeParam::Share::K_ORDER, 109, 53,
                                                     distinct_value);

            EXPECT_EQ(staged_tile<TypeParam>(source, 64, 109, 32, 53),
                      source.tile(64, 32, K_EDGE, K_MATRIX_TILE_DEPTH));
        }
    } // namespace Test
} // namespace SushiBLAS
