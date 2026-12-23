/**************************************************************************/
/* test_register_prefetch_stage.cpp                                       */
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
 * @file test_register_prefetch_stage.cpp
 * @brief Tests that the items of a group stage every unit of a tile through registers.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tiled_operand_layout.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/float_run.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/half_pair_fetch.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/register_prefetch_stage.hpp>

#include "support/poisoned_operand.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::TiledOperandLayout;
            using Kernels::TileOrder;
            using Kernels::SYCL::Detail::FloatRunFetch;
            using Kernels::SYCL::Detail::HalfPairFetch;
            using Kernels::SYCL::Detail::RegisterPrefetchStage;

            /// @brief Work-items of a 16 x 16 work-group.
            constexpr int K_ITEMS = 256;

            /** @brief Names a stage, its operand and the load width it reads with. */
            template<typename TileLayout, typename RunFetch, TileOrder Order, int Width>
            struct StageCase
            {
                using Layout = TileLayout; /**< Where the units lie. */
                using Fetch = RunFetch;    /**< How a run is read. */
                using Stage = RegisterPrefetchStage<TileLayout, RunFetch, Order>; /**< The stage. */
                static constexpr TileOrder K_ORDER = Order; /**< The operand's order. */
                static constexpr int K_WIDTH = Width;       /**< Elements of one load. */

                /** @brief K-steps of the tile. */
                static constexpr int K_TILE_K = TileLayout::K_DEPTH * RunFetch::K_STEPS;
            };

            /// @brief A FLOAT32 tile of 128 edge elements and 16 K-steps.
            using FloatTile = TiledOperandLayout<128, 16, 132, K_ITEMS>;

            /// @brief A HALF tile of 128 edge elements and 8 pairs of K-steps.
            using PairTile = TiledOperandLayout<128, 8, 136, K_ITEMS>;

            /** @brief Returns the first K-step of one FLOAT32 unit. */
            [[nodiscard]] float step_of(float unit, int)
            {
                return unit;
            }

            /** @brief Returns K-step @p step of a pair of halves. */
            [[nodiscard]] float step_of(std::uint32_t unit, int step)
            {
                return static_cast<float>(sycl::bit_cast<sycl::half>(
                    static_cast<std::uint16_t>(unit >> (step * 16))));
            }

            /** @brief Returns stage 1 of the tile after every item staged its share into it. */
            template<typename Case, typename Element>
            [[nodiscard]] std::vector<float> staged_tile(const PoisonedOperand<Element>& source,
                                                         int64_t edge0, int64_t edge_end,
                                                         int64_t k0, int64_t depth_end)
            {
                using Layout = typename Case::Layout;
                using Fragment = typename Case::Stage::Fragment;
                const typename Case::Stage stage{{source.elements().data(), source.access(), edge0,
                                                  edge_end, depth_end, Case::K_WIDTH}};
                std::vector<Fragment> fragments(static_cast<std::size_t>(2 * Layout::K_FRAGMENTS));
                Fragment* const tile = fragments.data();
                for (int tid = 0; tid < K_ITEMS; ++tid)
                {
                    Fragment held[Layout::K_LOADS];
                    stage.load(tile, 1, k0, tid, held);
                    stage.store(tile, 1, tid, held);
                }

                std::vector<float> values;
                for (int e = 0; e < Layout::K_EDGE; ++e)
                    for (int k = 0; k < Case::K_TILE_K; ++k)
                    {
                        const Fragment& run =
                            tile[Layout::K_FRAGMENTS +
                                 Layout::fragment_of(e, k / Case::Fetch::K_STEPS)];
                        values.push_back(step_of(run[e % 4], k % Case::Fetch::K_STEPS));
                    }
                return values;
            }
        } // namespace

        /** @brief Holds every fetch over operands of both orders. */
        template<typename Case>
        class Small_RegisterPrefetchStage : public ::testing::Test
        {

        };

        using StageCases = ::testing::Types<
            StageCase<FloatTile, FloatRunFetch<true>, TileOrder::EdgeContiguous, 4>,
            StageCase<FloatTile, FloatRunFetch<true>, TileOrder::DepthContiguous, 4>,
            StageCase<FloatTile, FloatRunFetch<false>, TileOrder::EdgeContiguous, 1>,
            StageCase<FloatTile, FloatRunFetch<false>, TileOrder::DepthContiguous, 1>,
            StageCase<PairTile, HalfPairFetch, TileOrder::EdgeContiguous, 1>,
            StageCase<PairTile, HalfPairFetch, TileOrder::DepthContiguous, 1>>;
        SB_TYPED_TEST_SUITE(Small_RegisterPrefetchStage, StageCases);

        TYPED_TEST(Small_RegisterPrefetchStage, HoldsTheElementsOfAWholeTile)
        {
            using Element = typename TypeParam::Stage::Element;
            const PoisonedOperand<Element> source(TypeParam::K_ORDER, 256, 32, distinct_value);

            EXPECT_EQ((staged_tile<TypeParam>(source, 128, 256, 16, 32)),
                      source.tile(128, 16, TypeParam::Layout::K_EDGE, TypeParam::K_TILE_K));
        }

        TYPED_TEST(Small_RegisterPrefetchStage, HoldsZerosPastBothExtentsOfTheOperand)
        {
            using Element = typename TypeParam::Stage::Element;
            // A load of four floats needs extents that are multiples of four.
            constexpr int64_t K_CUT = TypeParam::K_WIDTH == 4 ? 4 : 3;
            const PoisonedOperand<Element> source(TypeParam::K_ORDER, 168 + K_CUT, 24 + K_CUT,
                                                  distinct_value);

            EXPECT_EQ((staged_tile<TypeParam>(source, 128, 168 + K_CUT, 16, 24 + K_CUT)),
                      source.tile(128, 16, TypeParam::Layout::K_EDGE, TypeParam::K_TILE_K));
        }
    } // namespace Test
} // namespace SushiBLAS
