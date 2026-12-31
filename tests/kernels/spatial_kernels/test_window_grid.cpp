/**************************************************************************/
/* test_window_grid.cpp                                                   */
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
 * @file test_window_grid.cpp
 * @brief Tests where a window starts, what a tap adds to it, and which extents the grid holds.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial_kernels/window_grid.hpp>

#include "nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns two 3 x 4 x 2 images under a 3 x 3 window padded by one all round. */
            Spatial::WindowSpan padded_span()
            {
                Spatial::ConvGeometry g;
                g.kernel_h = 3;
                g.kernel_w = 3;
                g.pad_top = 1;
                g.pad_left = 1;
                return nhwc_span(2, 3, 4, 2, g, 1);
            }
        } // namespace

        TEST(Small_WindowGrid, AWindowStartsAPaddingBeforeItsOutputPosition)
        {
            const Kernels::WindowGrid grid = Kernels::window_grid(padded_span());

            // Window 15 is image 1, output row 0, output column 3; an image holds 24 elements.
            const Kernels::WindowGrid::Window window = grid.window(15);

            EXPECT_EQ(window.image, 24);
            EXPECT_EQ(window.h, -1);
            EXPECT_EQ(window.w, 2);
        }

        TEST(Small_WindowGrid, AnElementAddsItsTapAndItsChannel)
        {
            const Kernels::WindowGrid grid = Kernels::window_grid(padded_span());

            // Element 15 is (2 * 3 + 1) * 2 + 1: tap row 2, tap column 1, channel 1.
            const Kernels::WindowGrid::Tap tap = grid.tap(15);

            EXPECT_EQ(tap.h, 2);
            EXPECT_EQ(tap.w, 1);
            EXPECT_EQ(tap.channel, 1);
        }

        TEST(Small_WindowGrid, AnElementInsideTheImageHasItsNhwcOffset)
        {
            const Kernels::WindowGrid grid = Kernels::window_grid(padded_span());

            // Image 1, row -1 + 2, column 2 + 1, channel 1: 24 + 1 * 8 + 3 * 2 + 1.
            EXPECT_EQ(grid.offset(grid.window(15), grid.tap(15)), 39);
        }

        TEST(Small_WindowGrid, AnElementPastAnyOfTheFourEdgesIsPadding)
        {
            const Kernels::WindowGrid grid = Kernels::window_grid(padded_span());
            const Kernels::WindowGrid::Window first = grid.window(0);
            const Kernels::WindowGrid::Window last = grid.window(11);

            // Taps (0, 1) and (1, 0) of the first window; taps (2, 1) and (1, 2) of the last.
            EXPECT_EQ(grid.offset(first, grid.tap(2)), Kernels::WindowGrid::K_PADDING);
            EXPECT_EQ(grid.offset(first, grid.tap(6)), Kernels::WindowGrid::K_PADDING);
            EXPECT_EQ(grid.offset(last, grid.tap(14)), Kernels::WindowGrid::K_PADDING);
            EXPECT_EQ(grid.offset(last, grid.tap(10)), Kernels::WindowGrid::K_PADDING);
        }

        TEST(Small_WindowGrid, AnImageHoldsExtentsAndStridesOfThirtyTwoBits)
        {
            EXPECT_TRUE(Kernels::window_grid_holds(padded_span()));
        }

        TEST(Small_WindowGrid, ARowStridePastThirtyTwoBitsIsNotHeld)
        {
            Spatial::WindowSpan span = padded_span();
            span.in_row_stride = int64_t{std::numeric_limits<int32_t>::max()} + 1;

            EXPECT_FALSE(Kernels::window_grid_holds(span));
        }

        TEST(Small_WindowGrid, MoreWindowsThanThirtyTwoBitsCountAreNotHeld)
        {
            Spatial::WindowSpan span = padded_span();
            span.batch = int64_t{1} << 28;

            // 2^28 images of 12 windows are 3 * 2^30, past 2^31 - 1.
            EXPECT_FALSE(Kernels::window_grid_holds(span));
        }
    } // namespace Test
} // namespace SushiBLAS
