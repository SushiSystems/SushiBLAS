/**************************************************************************/
/* test_float_run.cpp                                                     */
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
 * @file test_float_run.cpp
 * @brief Tests that a run of four floats is read in loads of its width, zeros past an edge.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/float_run.hpp>

#include "support/poisoned_operand.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::SYCL::Detail::FloatRunFetch;
            using Floats = std::array<float, 4>;

            /// @brief Four floats on a 16-byte boundary.
            alignas(16) const std::array<float, 4> K_FLOATS = {1.0f, 2.0f, 3.0f, 4.0f};

            /** @brief Returns a fragment as an array. */
            [[nodiscard]] Floats lanes_of(const sycl::vec<float, 4>& run)
            {
                return Floats{run[0], run[1], run[2], run[3]};
            }

            /** @brief Returns the run at element 8 of a line whose extent is @p limit. */
            [[nodiscard]] Floats loaded(int64_t limit, bool line_ok, int width)
            {
                return lanes_of(Kernels::SYCL::Detail::load_float_run(K_FLOATS.data(), 8, limit,
                                                                      line_ok, width));
            }

            /** @brief Returns the block of the whole @p source, read in loads of @p width. */
            [[nodiscard]] FloatRunFetch<false>::Block block_of(
                const PoisonedOperand<float>& source, int64_t edge_end, int64_t depth_end,
                int width)
            {
                return {source.elements().data(), source.access(), 0, edge_end, depth_end, width};
            }
        } // namespace

        TEST(Small_FloatRun, ALoadOfFourIsKeptWholeOrDropped)
        {
            EXPECT_EQ(loaded(12, true, 4), (Floats{1, 2, 3, 4}));
            EXPECT_EQ(loaded(8, true, 4), (Floats{0, 0, 0, 0}));
        }

        TEST(Small_FloatRun, LoadsOfTwoAreCutAtAnEvenEdge)
        {
            EXPECT_EQ(loaded(12, true, 2), (Floats{1, 2, 3, 4}));
            EXPECT_EQ(loaded(10, true, 2), (Floats{1, 2, 0, 0}));
        }

        TEST(Small_FloatRun, SingleLoadsAreCutAtAnyEdge)
        {
            EXPECT_EQ(loaded(11, true, 1), (Floats{1, 2, 3, 0}));
            EXPECT_EQ(loaded(7, true, 1), (Floats{0, 0, 0, 0}));
        }

        TEST(Small_FloatRun, ALinePastTheOtherEdgeIsZeroAtEveryWidth)
        {
            EXPECT_EQ(loaded(12, false, 4), (Floats{0, 0, 0, 0}));
            EXPECT_EQ(loaded(12, false, 2), (Floats{0, 0, 0, 0}));
            EXPECT_EQ(loaded(12, false, 1), (Floats{0, 0, 0, 0}));
        }

        TEST(Small_FloatRun, AlongTheEdgeTheRunIsFourEdgeElementsOfOneKStep)
        {
            const PoisonedOperand<float> source(Kernels::TileOrder::EdgeContiguous, 11, 5,
                                                distinct_value);
            const auto block = block_of(source, 11, 5, 1);

            EXPECT_EQ(lanes_of(FloatRunFetch<false>::along_edge(block, 8, 3)),
                      (Floats{distinct_value(8, 3), distinct_value(9, 3), distinct_value(10, 3),
                              0}));
            EXPECT_EQ(lanes_of(FloatRunFetch<false>::along_edge(block, 8, 5)),
                      (Floats{0, 0, 0, 0}));
        }

        TEST(Small_FloatRun, AlongTheDepthTheRunIsFourKStepsOfOneEdgeElement)
        {
            const PoisonedOperand<float> source(Kernels::TileOrder::DepthContiguous, 5, 8,
                                                distinct_value);
            const auto block = block_of(source, 5, 8, 4);

            EXPECT_EQ(lanes_of(FloatRunFetch<true>::along_depth(block, 3, 4)),
                      (Floats{distinct_value(3, 4), distinct_value(3, 5), distinct_value(3, 6),
                           distinct_value(3, 7)}));
            EXPECT_EQ(lanes_of(FloatRunFetch<true>::along_depth(block, 5, 4)),
                      (Floats{0, 0, 0, 0}));
        }
    } // namespace Test
} // namespace SushiBLAS
