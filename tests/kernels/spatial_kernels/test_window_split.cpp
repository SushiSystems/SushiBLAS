/**************************************************************************/
/* test_window_split.cpp                                                  */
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
 * @file test_window_split.cpp
 * @brief Tests window_split_of and image_entry_elements on a hand-worked window operation.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/split_join.hpp>
#include <SushiRuntime/machine/whole_map.hpp>
#include <SushiRuntime/machine/windowed_band_map.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_split.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /**
             * @brief Returns the split of a float operation over 3 entries: a 4 x 4 x 2 input in
             *        slot 0 from byte 16, 8 taps in slot 1 read whole, a 2 x 2 x 2 output in slot 2,
             *        100 operations an entry.
             */
            [[nodiscard]] SushiRuntime::NodeSplit three_entry_split()
            {
                Kernels::WindowSplitShape shape;
                shape.batch = 3;
                shape.banded_reads.push_back(Kernels::BatchPlace{0, 16, 4, 32, 32});
                shape.whole_reads.push_back(Kernels::WholePlace{1, 0, 4, 8});
                shape.writes.push_back(Kernels::BatchPlace{2, 0, 4, 8, 8});
                shape.entry_operations = 100;
                return Kernels::window_split_of(shape);
            }
        } // namespace

        /** @brief Tests that the axis is the batch entries, cut on any entry, with no join. */
        TEST(Small_WindowSplit, TheAxisIsTheBatchEntries)
        {
            const SushiRuntime::NodeSplit split = three_entry_split();

            EXPECT_EQ(split.axis, std::uint32_t{0});
            EXPECT_EQ(split.extent, std::uint64_t{3});
            EXPECT_EQ(split.grain, std::uint64_t{1});
            EXPECT_EQ(split.join, SushiRuntime::SplitJoin{});
        }

        /** @brief Tests that a part reads its own input entries and the taps whole. */
        TEST(Small_WindowSplit, APartReadsItsEntriesAndTheTapsWhole)
        {
            const SushiRuntime::NodeSplit split = three_entry_split();

            ASSERT_EQ(split.reads.size(), std::size_t{2});
            EXPECT_EQ(split.reads[0], (SushiRuntime::OperandMap{0, {SushiRuntime::WindowedBandMap{16, 128, 128}}}));
            EXPECT_EQ(split.reads[1], (SushiRuntime::OperandMap{1, {SushiRuntime::WholeMap{32}}}));
        }

        /** @brief Tests that a part writes only its own output entries. */
        TEST(Small_WindowSplit, APartWritesItsOwnEntries)
        {
            const SushiRuntime::NodeSplit split = three_entry_split();

            ASSERT_EQ(split.writes.size(), std::size_t{1});
            EXPECT_EQ(split.writes[0], (SushiRuntime::OperandMap{2, {SushiRuntime::WindowedBandMap{0, 32, 32}}}));
        }

        /** @brief Tests that an entry costs its operations and its own bytes, and the taps move once. */
        TEST(Small_WindowSplit, AnEntryCostsItsBytesAndTheTapsMoveOnce)
        {
            const SushiRuntime::NodeSplit split = three_entry_split();

            EXPECT_EQ(split.cost.operations.linear, std::uint64_t{100});
            EXPECT_EQ(split.cost.bytes.linear, std::uint64_t{128 + 32});
            EXPECT_EQ(split.cost.bytes.fixed, std::uint64_t{32});
        }

        /** @brief Tests that an entry spans from its first element to its last through the strides. */
        TEST(Small_WindowSplit, AnEntrySpansFirstToLastThroughTheStrides)
        {
            // Rows 10 apart, columns 3 apart: (2 - 1) * 10 + (3 - 1) * 3 + (2 - 1) * 1 + 1.
            EXPECT_EQ(Kernels::image_entry_elements(2, 3, 2, Kernels::Indexing::Strides{40, 10, 3, 1}), 18);
            EXPECT_EQ(Kernels::image_entry_elements(0, 3, 2, Kernels::Indexing::Strides{40, 10, 3, 1}), 0);
        }
    } // namespace Test
} // namespace SushiBLAS
