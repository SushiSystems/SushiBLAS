/**************************************************************************/
/* test_window_access.cpp                                                 */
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
 * @file test_window_access.cpp
 * @brief Tests that the window access reads the im2col matrix out of the image, and when its runs
 *        are whole.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/spatial_kernels/reference/im2col.hpp>
#include <SushiBLAS/spatial_kernels/window_access.hpp>
#include "nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Windows = Kernels::WindowAccess<Kernels::WindowAxis::Rows>;

            /** @brief Returns every element @p access reads of a rows x cols matrix, row by row. */
            template<typename Access>
            std::vector<float> matrix_read(const Access& access, const std::vector<float>& image,
                                           int64_t rows, int64_t cols)
            {
                std::vector<float> matrix;
                for (int64_t r = 0; r < rows; ++r)
                    for (int64_t c = 0; c < cols; ++c)
                        matrix.push_back(access.at(image.data(), r, c));
                return matrix;
            }

            /** @brief Returns the access over a dense image of @p channels channels. */
            Windows dense_windows(int64_t channels)
            {
                return Windows{Kernels::window_grid(
                    nhwc_span(2, 7, 6, channels, uneven_geometry(), 1))};
            }
        } // namespace

        TEST(Small_WindowAccess, EveryElementIsThatOfTheIm2colMatrix)
        {
            const Spatial::WindowSpan span = nhwc_span(2, 7, 6, 3, uneven_geometry(), 1);
            const std::vector<float> image = small_integers<float>(span.input_elements(), 1);
            std::vector<float> cols(
                static_cast<std::size_t>(span.windows() * span.patch_elements()));
            Kernels::Reference::im2col(span, Spatial::ColumnSpan{span.patch_elements(), 1},
                                       image.data(), cols.data());

            EXPECT_EQ(matrix_read(Windows{Kernels::window_grid(span)}, image, span.windows(),
                                  span.patch_elements()),
                      cols);
        }

        TEST(Small_WindowAccess, TheTransposeReadsRowsAsColumns)
        {
            const Windows windows = dense_windows(3);

            // Window 9, element 13 of the matrix is row 13, column 9 of its transpose.
            EXPECT_EQ(windows.transposed().offset(13, 9), windows.offset(9, 13));
        }

        TEST(Small_WindowAccess, TheRunsLieAlongTheElementsOfAWindow)
        {
            using Transposed = Windows::Transposed;

            EXPECT_EQ(Kernels::GemmOperandTraits<Windows>::K_RUNS, Kernels::OperandRuns::AlongRows);
            EXPECT_EQ(Kernels::GemmOperandTraits<Transposed>::K_RUNS,
                      Kernels::OperandRuns::AlongColumns);
        }

        TEST(Small_WindowAccess, AMultipleOfFourChannelsHoldsWholeRuns)
        {
            EXPECT_TRUE(dense_windows(8).holds_whole_runs(8));
            EXPECT_FALSE(dense_windows(6).holds_whole_runs(4));
        }

        TEST(Small_WindowAccess, ChannelsThatAreNotAdjacentHoldNoWholeRuns)
        {
            Windows windows = dense_windows(8);
            windows.grid.channel_stride = 2;

            EXPECT_FALSE(windows.holds_whole_runs(4));
        }
    } // namespace Test
} // namespace SushiBLAS
