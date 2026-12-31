/**************************************************************************/
/* test_phase_pixels.cpp                                                  */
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
 * @file test_phase_pixels.cpp
 * @brief Tests where the pixels of a stride phase lie and which outputs its grid reads for them.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/phase_pixels.hpp>
#include <SushiBLAS/spatial_kernels/stride_phase.hpp>
#include <SushiBLAS/spatial_kernels/window_grid.hpp>
#include "nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns two 6 x 8 x 3 images under a 3 x 3 window of stride two. */
            Spatial::WindowSpan strided_span()
            {
                Spatial::ConvGeometry g;
                g.kernel_h = 3;
                g.kernel_w = 3;
                g.stride_h = 2;
                g.stride_w = 2;
                g.pad_top = 1;
                g.pad_left = 1;
                return nhwc_span(2, 6, 8, 3, g, 0);
            }

            /** @brief Returns the phase of the pixels of an even row and an odd column. */
            Kernels::StridePhasePair even_row_odd_column()
            {
                return Kernels::stride_phase_of(strided_span(), 1);
            }
        } // namespace

        TEST(Small_PhasePixels, APixelLiesAStrideFromTheOneBeforeIt)
        {
            const Kernels::PhasePixels pixels =
                Kernels::phase_pixels(strided_span(), even_row_odd_column());

            // Pixel 12 + 1 * 4 + 2 is image 1, row 2, column 5: 144 elements an image, 24 a row.
            EXPECT_EQ(pixels.index(18, 2), 144 + 2 * 24 + 5 * 3 + 2);
        }

        TEST(Small_PhasePixels, TheGridReadsTheOutputThatReachesThePixelThroughATap)
        {
            constexpr int64_t K_FILTERS = 7;
            const Kernels::WindowGrid grid =
                Kernels::phase_output_grid(strided_span(), even_row_odd_column(), K_FILTERS);

            // Pixel (2, 5) of image 1 is tap (1, 0) of output (1, 3), tap (1, 2) of output (1, 2).
            EXPECT_EQ(grid.offset(grid.window(18), grid.tap(4)), ((1 * 3 + 1) * 4 + 3) * 7 + 4);
            EXPECT_EQ(grid.offset(grid.window(18), grid.tap(11)), ((1 * 3 + 1) * 4 + 2) * 7 + 4);
        }

        TEST(Small_PhasePixels, AnOutputPastTheEdgeIsPadding)
        {
            const Kernels::WindowGrid grid =
                Kernels::phase_output_grid(strided_span(), even_row_odd_column(), 1);

            // Pixel (0, 7) would be tap 0 of output column 4, and there are 4 columns.
            EXPECT_EQ(grid.offset(grid.window(3), grid.tap(0)), Kernels::WindowGrid::K_PADDING);
        }
    } // namespace Test
} // namespace SushiBLAS
