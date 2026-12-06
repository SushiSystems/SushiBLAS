/**************************************************************************/
/* test_window_combine.cpp                                                */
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
 * @file test_window_combine.cpp
 * @brief Tests what each window combine does with the cells a walk visits, on hand-worked cells.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_walk.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_combine.hpp>

#include "../nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace Indexing = Kernels::Indexing;
        namespace KS = Kernels::SYCL;

        namespace
        {
            /** @brief Holds the strides of a dense 1 x 2 x 2 x 1 tensor. */
            constexpr Indexing::Strides K_DENSE_2X2{4, 2, 1, 1};

            /** @brief Returns the geometry of a square window of extent and stride 1. */
            Spatial::ConvGeometry square_window(int64_t extent)
            {
                Spatial::ConvGeometry g;
                g.kernel_h = extent;
                g.kernel_w = extent;
                return g;
            }

            /** @brief Runs combine over the given taps of home, then stores the result. */
            template<typename Combine>
            void fold(const Combine& combine, const Indexing::PixelCoord& home,
                      const std::vector<Indexing::WindowTap>& taps)
            {
                typename Combine::State state = combine.start(home);
                for (const Indexing::WindowTap& tap : taps)
                    combine.step(state, home, tap);
                combine.finish(state, home);
            }
        } // namespace

        TEST(Small_WindowCombine, WindowSumStoresTheSumOfTheVisitedCellsAtTheHomeCell)
        {
            const std::vector<double> src{1.0, 2.0, 3.0, 4.0};
            std::vector<double> dst(4, 0.0);
            const KS::WindowSum<double> sum(src.data(), K_DENSE_2X2, dst.data(), K_DENSE_2X2);

            // Cells (0, 1) and (1, 1) hold 2 and 4; home (1, 1) sits at offset 3.
            fold(sum, {0, 1, 1, 0}, {{0, 0, 0, 1}, {1, 0, 1, 1}});

            EXPECT_EQ(dst, (std::vector<double>{0.0, 0.0, 0.0, 6.0}));
        }

        TEST(Small_WindowCombine, WindowMeanStoresTheSumOverTheCount)
        {
            const std::vector<double> src{1.0, 2.0, 3.0, 4.0};
            std::vector<double> dst(4, 0.0);
            const KS::WindowMean<double> mean(src.data(), K_DENSE_2X2, dst.data(), K_DENSE_2X2,
                                              4.0);

            fold(mean, {0, 0, 0, 0}, {{0, 0, 0, 0}, {0, 1, 0, 1}});

            EXPECT_EQ(dst[0], 0.75);
        }

        TEST(Small_WindowCombine, WindowScaledSumStoresTheSumOfEachCellOverTheCount)
        {
            const std::vector<double> src{1.0, 2.0, 3.0, 4.0};
            std::vector<double> dst(4, 0.0);
            const KS::WindowScaledSum<double> scaled(src.data(), K_DENSE_2X2, dst.data(),
                                                     K_DENSE_2X2, 8.0);

            // 3 / 8 + 4 / 8, both exact.
            fold(scaled, {0, 0, 0, 0}, {{1, 0, 1, 0}, {1, 1, 1, 1}});

            EXPECT_EQ(dst[0], 0.875);
        }

        TEST(Small_WindowCombine, WindowDotWeighsEachCellByTheTapOfItsWindowPosition)
        {
            const std::vector<double> src{1.0, 2.0, 3.0, 4.0};
            const std::vector<double> weights{10.0, 100.0};
            std::vector<double> dst(4, 0.0);
            const KS::WindowDot<double> dot(src.data(), K_DENSE_2X2, weights.data(),
                                            Spatial::TapSpan{2, 1, 1}, dst.data(), K_DENSE_2X2);

            // 1 * 10 + 2 * 100.
            fold(dot, {0, 0, 0, 0}, {{0, 0, 0, 0}, {0, 1, 0, 1}});

            EXPECT_EQ(dst[0], 210.0);
        }

        TEST(Small_WindowCombine, WindowArgMaxKeepsTheFirstMaximumAndItsFlatIndex)
        {
            const Spatial::WindowSpan span = nhwc_span(1, 2, 2, 1, square_window(2), 0);
            const std::vector<double> src{3.0, 7.0, 7.0, 1.0};
            std::vector<double> dst(1, 0.0);
            std::vector<int64_t> indices(1, -5);
            const KS::WindowArgMax<double> arg_max(span, src.data(), dst.data(), indices.data());

            fold(arg_max, {0, 0, 0, 0}, {{0, 0, 0, 0}, {0, 1, 0, 1}, {1, 0, 1, 0}, {1, 1, 1, 1}});

            EXPECT_EQ(dst[0], 7.0);
            EXPECT_EQ(indices[0], 1);
        }

        TEST(Small_WindowCombine, WindowRoutedSumAddsOnlyTheGradientsWhoseArgmaxIsTheHomeCell)
        {
            const Spatial::WindowSpan span = nhwc_span(1, 2, 2, 1, square_window(1), 0);
            const std::vector<double> dy{5.0, 6.0, 7.0, 8.0};
            const std::vector<int64_t> indices{0, 3, 3, 0};
            std::vector<double> dx(4, 0.0);
            const KS::WindowRoutedSum<double> routed(span, dy.data(), indices.data(), dx.data());

            // Home (1, 1) has flat index 3; outputs (0, 1) and (1, 0) point to it, (1, 1) does not.
            fold(routed, {0, 1, 1, 0}, {{0, 0, 0, 1}, {0, 0, 1, 0}, {0, 0, 1, 1}});

            EXPECT_EQ(dx, (std::vector<double>{0.0, 0.0, 0.0, 13.0}));
        }

        TEST(Small_WindowCombine, WindowColumnSumAddsTheColumnEntryOfEachVisitedWindowAndTap)
        {
            const Spatial::WindowSpan span = nhwc_span(1, 2, 2, 1, square_window(2), 0);
            const std::vector<double> cols{10.0, 20.0, 30.0, 40.0};
            std::vector<double> dst(4, 0.0);
            Spatial::ColumnSpan layout;
            layout.row_stride = 4;
            layout.element_stride = 1;
            const KS::WindowColumnSum<double> column_sum(span, layout, cols.data(), dst.data());

            // The one window takes input (1, 0) through tap (1, 0), patch column 2.
            fold(column_sum, {0, 1, 0, 0}, {{1, 0, 0, 0}});

            EXPECT_EQ(dst, (std::vector<double>{0.0, 0.0, 30.0, 0.0}));
        }
    } // namespace Test
} // namespace SushiBLAS
