/**************************************************************************/
/* test_reduce_levels.cpp                                                 */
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
 * @file test_reduce_levels.cpp
 * @brief Tests which memory each level of a reduction reads and writes, on the host recorder.
 * @author Mustafa Garip
 * @see tests/foundation/graph_primitives/README.md
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/graph_primitives/element_window.hpp>
#include <SushiBLAS/graph_primitives/fixed_order_reduce.hpp>
#include <SushiBLAS/graph_primitives/host_buffer.hpp>
#include <SushiBLAS/graph_primitives/host_primitive_recorder.hpp>
#include <SushiBLAS/graph_primitives/reduce_levels.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Levels = GraphPrimitives::Detail;
            using Words = GraphPrimitives::HostBuffer<std::uint32_t>;

            /// @brief Holds a count two levels fold: two tiles, then their two partials.
            constexpr std::size_t K_TWO_LEVELS = 2 * GraphPrimitives::K_REDUCE_TILE;

            /// @brief Holds the element of the output the result goes to.
            constexpr std::size_t K_OUTPUT_AT = 3;

            /** @brief Holds a reduction of K_TWO_LEVELS words with its scratch taken. */
            class Small_GraphPrimitivesReduceLevels : public ::testing::Test
            {
                protected:
                    Small_GraphPrimitivesReduceLevels()
                        : input_(K_TWO_LEVELS), output_(K_OUTPUT_AT + 1),
                          levels_(Levels::plan_reduction(K_TWO_LEVELS)),
                          scratch_(*Levels::take_reduce_scratch(recorder_, input_, levels_))
                    {

                    }

                    /** @brief Returns the operands of the level at index, which also reads extra. */
                    template <class... Regions>
                    [[nodiscard]] Levels::ReduceLevelOperands<std::uint32_t>
                    operands(std::size_t index, const Regions&... extra) const
                    {
                        return Levels::reduce_level_operands(
                            levels_, index, Levels::elements(input_, 0, K_TWO_LEVELS),
                            Levels::elements(output_, K_OUTPUT_AT, 1), scratch_, extra...);
                    }

                    /// @brief Hands out the scratch.
                    GraphPrimitives::HostPrimitiveRecorder recorder_;
                    /// @brief Holds the values.
                    Words input_;
                    /// @brief Receives the result at K_OUTPUT_AT.
                    Words output_;
                    /// @brief Holds the two levels.
                    std::vector<Levels::ReduceLevel> levels_;
                    /// @brief Holds the partials of the first level.
                    Levels::ReduceScratch<std::uint32_t> scratch_;
            };
        } // namespace

        /** @brief Tests that the first level reads the input and the last writes the output. */
        TEST_F(Small_GraphPrimitivesReduceLevels, TheEndsAreTheInputAndTheOutput)
        {
            ASSERT_EQ(levels_.size(), std::size_t{2});

            EXPECT_EQ(operands(0).source, input_.data());
            EXPECT_EQ(operands(1).destination, output_.data() + K_OUTPUT_AT);
        }

        /** @brief Tests that a level folds the partials the level before it wrote and orders after it. */
        TEST_F(Small_GraphPrimitivesReduceLevels, ALevelReadsWhatTheLevelBeforeItWrote)
        {
            const auto first = operands(0);
            const auto second = operands(1);

            EXPECT_EQ(second.source, first.destination);
            EXPECT_TRUE(second.reads.keys.front().overlaps(first.writes.keys.front()));
        }

        /** @brief Tests that every level also reads the region a caller adds. */
        TEST_F(Small_GraphPrimitivesReduceLevels, EveryLevelReadsTheRegionACallerAdds)
        {
            const Words state(1);

            EXPECT_TRUE(operands(0, state.region()).reads.keys.back().overlaps(state.region()));
            EXPECT_TRUE(operands(1, state.region()).reads.keys.back().overlaps(state.region()));
        }

        /** @brief Tests that a count one level folds takes no scratch. */
        TEST_F(Small_GraphPrimitivesReduceLevels, ASingleLevelTakesNoScratch)
        {
            const auto taken = Levels::take_reduce_scratch(
                recorder_, input_, Levels::plan_reduction(GraphPrimitives::K_REDUCE_TILE));

            ASSERT_TRUE(taken);
            EXPECT_EQ(taken->data, nullptr);
            EXPECT_FALSE(taken->region.whole().valid());
        }
    } // namespace Test
} // namespace SushiBLAS
