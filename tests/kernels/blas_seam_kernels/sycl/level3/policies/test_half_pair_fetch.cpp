/**************************************************************************/
/* test_half_pair_fetch.cpp                                               */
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
 * @file test_half_pair_fetch.cpp
 * @brief Tests that a run of HALF pairs holds two K-steps a unit, zeros past an edge.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/half_pair_fetch.hpp>

#include "support/poisoned_operand.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::SYCL::Detail::HalfPairFetch;

            /// @brief The K-steps 2p and 2p + 1 of four units.
            using Pairs = std::array<std::array<float, 2>, 4>;

            /** @brief Returns the half in the low 16 bits of a word. */
            [[nodiscard]] float low_half(std::uint32_t word)
            {
                return static_cast<float>(
                    sycl::bit_cast<sycl::half>(static_cast<std::uint16_t>(word)));
            }

            /** @brief Returns the halves of a run, the low half of each unit first. */
            [[nodiscard]] Pairs pairs_of(const HalfPairFetch::Fragment& run)
            {
                return Pairs{{{low_half(run[0]), low_half(run[0] >> 16)},
                              {low_half(run[1]), low_half(run[1] >> 16)},
                              {low_half(run[2]), low_half(run[2] >> 16)},
                              {low_half(run[3]), low_half(run[3] >> 16)}}};
            }

            /** @brief Returns the block of the whole @p source. */
            [[nodiscard]] HalfPairFetch::Block block_of(const PoisonedOperand<sycl::half>& source,
                                                        int64_t edge_end, int64_t depth_end)
            {
                return {source.elements().data(), source.access(), 0, edge_end, depth_end, 1};
            }

            /** @brief Returns K-steps k and k + 1 of edge element e. */
            [[nodiscard]] std::array<float, 2> pair_at(int64_t e, int64_t k)
            {
                return {distinct_value(e, k), distinct_value(e, k + 1)};
            }
        } // namespace

        TEST(Small_HalfPairFetch, AlongTheEdgeEachUnitPairsTwoKSteps)
        {
            const PoisonedOperand<sycl::half> source(Kernels::TileOrder::EdgeContiguous, 11, 5,
                                                     distinct_value);
            const auto block = block_of(source, 11, 5);

            EXPECT_EQ(pairs_of(HalfPairFetch::along_edge(block, 4, 2)),
                      (Pairs{pair_at(4, 2), pair_at(5, 2), pair_at(6, 2), pair_at(7, 2)}));
        }

        TEST(Small_HalfPairFetch, AlongTheEdgeTheElementsPastBothExtentsAreZero)
        {
            const PoisonedOperand<sycl::half> source(Kernels::TileOrder::EdgeContiguous, 11, 5,
                                                     distinct_value);
            const auto block = block_of(source, 11, 5);

            // K-step 5 and edge element 11 are the first ones outside.
            EXPECT_EQ(pairs_of(HalfPairFetch::along_edge(block, 8, 4)),
                      (Pairs{{{distinct_value(8, 4), 0},
                              {distinct_value(9, 4), 0},
                              {distinct_value(10, 4), 0},
                              {0, 0}}}));
        }

        TEST(Small_HalfPairFetch, AlongTheDepthTheRunIsEightKStepsOfOneEdgeElement)
        {
            const PoisonedOperand<sycl::half> source(Kernels::TileOrder::DepthContiguous, 3, 16,
                                                     distinct_value);
            const auto block = block_of(source, 3, 16);

            EXPECT_EQ(pairs_of(HalfPairFetch::along_depth(block, 2, 8)),
                      (Pairs{pair_at(2, 8), pair_at(2, 10), pair_at(2, 12), pair_at(2, 14)}));
        }

        TEST(Small_HalfPairFetch, AlongTheDepthTheElementsPastBothExtentsAreZero)
        {
            const PoisonedOperand<sycl::half> source(Kernels::TileOrder::DepthContiguous, 3, 11,
                                                     distinct_value);
            const auto block = block_of(source, 3, 11);

            EXPECT_EQ(pairs_of(HalfPairFetch::along_depth(block, 2, 8)),
                      (Pairs{{pair_at(2, 8), {distinct_value(2, 10), 0}, {0, 0}, {0, 0}}}));
            EXPECT_EQ(pairs_of(HalfPairFetch::along_depth(block, 3, 8)), Pairs{});
        }
    } // namespace Test
} // namespace SushiBLAS
