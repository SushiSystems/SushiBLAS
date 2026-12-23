/**************************************************************************/
/* test_tiled_operand_layout.cpp                                          */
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
 * @file test_tiled_operand_layout.cpp
 * @brief Tests that the items of a SIMT tile stage every unit once, inside its storage.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <set>
#include <utility>

#include <gtest/gtest.h>

#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tiled_operand_layout.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::TiledOperandLayout;
            using Kernels::TiledRun;
            using Kernels::TileOrder;

            /// @brief Work-items of a 16 x 16 work-group.
            constexpr int K_ITEMS = 256;

            /// @brief The A tile of the FLOAT32 Large shape, 128 rows by 16 K-steps.
            using LargeTile = TiledOperandLayout<128, 16, 132, K_ITEMS>;

            /// @brief The A tile of the HALF Large shape, 128 rows by 8 pairs of K-steps.
            using PairTile = TiledOperandLayout<128, 8, 136, K_ITEMS>;

            /// @brief The A tile of the FLOAT32 Dense shape, 64 rows by 16 K-steps.
            using DenseTile = TiledOperandLayout<64, 16, 68, K_ITEMS>;

            /** @brief Returns the units (e, k) the runs of every item cover. */
            template<typename Layout, TileOrder Order>
            [[nodiscard]] std::set<std::pair<int, int>> covered_units()
            {
                std::set<std::pair<int, int>> units;
                for (int tid = 0; tid < K_ITEMS; ++tid)
                    for (int load = 0; load < Layout::K_LOADS; ++load)
                        for (int step = 0; step < 4; ++step)
                        {
                            const TiledRun at = Layout::template run_of<Order>(tid, load);
                            const bool by_edge = Order == TileOrder::EdgeContiguous;
                            units.emplace(at.e + (by_edge ? step : 0),
                                          at.k + (by_edge ? 0 : step));
                        }
                return units;
            }

            /** @brief Returns every unit (e, k) of a tile. */
            template<typename Layout>
            [[nodiscard]] std::set<std::pair<int, int>> units_of_tile()
            {
                std::set<std::pair<int, int>> units;
                for (int e = 0; e < Layout::K_EDGE; ++e)
                    for (int k = 0; k < Layout::K_DEPTH; ++k)
                        units.emplace(e, k);
                return units;
            }

            /** @brief Returns the slots (fragment, lane) the units of a tile lie in. */
            template<typename Layout>
            [[nodiscard]] std::set<std::pair<int, int>> slots_of_tile()
            {
                std::set<std::pair<int, int>> slots;
                for (int e = 0; e < Layout::K_EDGE; ++e)
                    for (int k = 0; k < Layout::K_DEPTH; ++k)
                        slots.emplace(Layout::fragment_of(e, k), e % 4);
                return slots;
            }
        } // namespace

        /** @brief Holds the layouts of the shipped tiles as types. */
        template<typename Layout>
        class Small_TiledOperandLayout : public ::testing::Test
        {

        };

        using ShippedTiles = ::testing::Types<LargeTile, PairTile, DenseTile>;
        SB_TYPED_TEST_SUITE(Small_TiledOperandLayout, ShippedTiles);

        TYPED_TEST(Small_TiledOperandLayout, RunsAlongTheEdgeCoverTheTile)
        {
            EXPECT_EQ((covered_units<TypeParam, TileOrder::EdgeContiguous>()),
                      units_of_tile<TypeParam>());
        }

        TYPED_TEST(Small_TiledOperandLayout, RunsAlongTheDepthCoverTheTile)
        {
            EXPECT_EQ((covered_units<TypeParam, TileOrder::DepthContiguous>()),
                      units_of_tile<TypeParam>());
        }

        TYPED_TEST(Small_TiledOperandLayout, EachUnitHasASlotOfItsOwnInsideOneStage)
        {
            const std::set<std::pair<int, int>> slots = slots_of_tile<TypeParam>();

            EXPECT_EQ(slots.size(),
                      static_cast<std::size_t>(TypeParam::K_EDGE * TypeParam::K_DEPTH));
            EXPECT_GE(slots.begin()->first, 0);
            EXPECT_LT(slots.rbegin()->first, TypeParam::K_FRAGMENTS);
        }

        TEST(Small_TiledOperandLayoutShare, AnItemLoadsTwoRunsOfALargeTileAndOneOfADenseTile)
        {
            EXPECT_EQ(LargeTile::K_LOADS, 2);
            EXPECT_EQ(PairTile::K_LOADS, 1);
            EXPECT_EQ(DenseTile::K_LOADS, 1);
        }
    } // namespace Test
} // namespace SushiBLAS
