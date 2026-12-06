/**************************************************************************/
/* test_window_walk.cpp                                                   */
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
 * @file test_window_walk.cpp
 * @brief Tests the cells and the visiting order of the three window walks against hand values.
 * @author Mustafa Garip
 */

#include <array>
#include <vector>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial_kernels/window_walk.hpp>

#include "nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace Indexing = Kernels::Indexing;

        namespace
        {
            /** @brief Holds one visited tap as `{r, s, h, w}`. */
            using VisitedTap = std::array<int64_t, 4>;

            /** @brief Returns the 3 x 3 stride-1 window padded by one on every side. */
            Spatial::ConvGeometry padded_three_by_three()
            {
                Spatial::ConvGeometry g;
                g.kernel_h = 3;
                g.kernel_w = 3;
                g.pad_top = 1;
                g.pad_left = 1;
                return g;
            }

            /** @brief Returns the taps walk visits from home, in visiting order. */
            template<typename Walk>
            std::vector<VisitedTap> visited_taps(const Walk& walk, const Indexing::PixelCoord& home)
            {
                std::vector<VisitedTap> taps;
                walk.walk(home, [&](const Indexing::WindowTap& tap)
                {
                    taps.push_back({tap.r, tap.s, tap.h, tap.w});
                });
                return taps;
            }
        } // namespace

        TEST(Small_WindowWalk, GatherWalkVisitsTheInExtentTapsOfACornerRowsThenColumns)
        {
            const Indexing::GatherWalk walk(nhwc_span(1, 3, 3, 1, padded_three_by_three(), 1));

            // Output (0, 0) reads input rows -1..1 and columns -1..1; the padding is skipped.
            const std::vector<VisitedTap> expected = {{1, 1, 0, 0}, {1, 2, 0, 1},
                                                      {2, 1, 1, 0}, {2, 2, 1, 1}};
            EXPECT_EQ(visited_taps(walk, walk.home(0)), expected);
        }

        TEST(Small_WindowWalk, ScatterWalkVisitsTheWindowsThatReadACornerRowsThenColumns)
        {
            const Indexing::ScatterWalk walk(nhwc_span(1, 3, 3, 1, padded_three_by_three(), 1));

            // Input (0, 0) is tap r of output row 1 - r, for r = 0 and 1 only.
            const std::vector<VisitedTap> expected = {{0, 0, 1, 1}, {0, 1, 1, 0},
                                                      {1, 0, 0, 1}, {1, 1, 0, 0}};
            EXPECT_EQ(visited_taps(walk, walk.home(0)), expected);
        }

        TEST(Small_WindowWalk, BlockWalkVisitsTheWholeOutputBlockRowsThenColumns)
        {
            const Indexing::BlockWalk walk(nhwc_span(1, 2, 2, 1, Spatial::ConvGeometry{}, 0), 2, 3);

            // Input (1, 1) at scale 2 x 3 is output rows 2..3 and columns 3..5.
            const std::vector<VisitedTap> expected = {{0, 0, 2, 3}, {0, 1, 2, 4}, {0, 2, 2, 5},
                                                      {1, 0, 3, 3}, {1, 1, 3, 4}, {1, 2, 3, 5}};
            EXPECT_EQ(visited_taps(walk, Indexing::PixelCoord{0, 1, 1, 0}), expected);
        }

        TEST(Small_WindowWalk, GatherWalkLaunchesOneCellPerOutputElement)
        {
            Spatial::ConvGeometry g;
            g.kernel_h = 2;
            g.kernel_w = 2;

            // 2 images of 4 x 5 under a 2 x 2 window give 3 x 4 outputs of 3 channels.
            EXPECT_EQ(Indexing::GatherWalk(nhwc_span(2, 4, 5, 3, g, 0)).cells(), 2 * 3 * 4 * 3);
        }

        TEST(Small_WindowWalk, ScatterWalkLaunchesOneCellPerInputElement)
        {
            Spatial::ConvGeometry g;
            g.kernel_h = 2;
            g.kernel_w = 2;

            EXPECT_EQ(Indexing::ScatterWalk(nhwc_span(2, 4, 5, 3, g, 0)).cells(), 2 * 4 * 5 * 3);
        }
    } // namespace Test
} // namespace SushiBLAS
