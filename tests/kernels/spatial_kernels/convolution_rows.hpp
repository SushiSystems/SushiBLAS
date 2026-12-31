/**************************************************************************/
/* convolution_rows.hpp                                                   */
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
 * @file convolution_rows.hpp
 * @brief Declares ConvolutionRow, the shape of one convolution, and the rows the tests share.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include "nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds the shape of one convolution over a dense NHWC image. */
        struct ConvolutionRow
        {
            /** @brief Returns the span of the image and its windows. */
            [[nodiscard]] Spatial::WindowSpan span() const
            {
                return nhwc_span(batch, height, width, channels, geometry, pad_after);
            }

            /** @brief Returns the elements of the image. */
            [[nodiscard]] std::size_t input_elements() const
            {
                return static_cast<std::size_t>(span().input_elements());
            }

            /** @brief Returns the elements of the filter bank. */
            [[nodiscard]] std::size_t bank_elements() const
            {
                return static_cast<std::size_t>(filters * span().patch_elements());
            }

            /** @brief Returns the elements of the output. */
            [[nodiscard]] std::size_t output_elements() const
            {
                return static_cast<std::size_t>(span().windows() * filters);
            }

            const char* name;               /**< The row's suffix. */
            int64_t batch;                  /**< Images. */
            int64_t height;                 /**< Rows of an image. */
            int64_t width;                  /**< Columns of an image. */
            int64_t channels;               /**< Channels of the image. */
            int64_t filters;                /**< Channels of the output. */
            Spatial::ConvGeometry geometry; /**< The window. */
            int64_t pad_after;              /**< Padding below and to the right. */
        };

        /** @brief Names a row by its name. */
        [[nodiscard]] inline std::string convolution_row_name(
            const ::testing::TestParamInfo<ConvolutionRow>& info)
        {
            return info.param.name;
        }

        /**
         * @brief Holds the rows the small and the device tests share: a dense and a strided window,
         *        a stride longer than the window, which leaves pixels no window reads, and a window
         *        whose stride and dilation differ along the two axes.
         */
        inline const ConvolutionRow K_SMALL_CONVOLUTION_ROWS[] = {
            {"Dense", 2, 6, 5, 4, 3, {3, 3, 1, 1, 1, 1, 1, 1}, 1},
            {"StrideTwo", 1, 7, 8, 3, 5, {3, 3, 2, 2, 1, 1, 1, 1}, 1},
            {"StridePastTheWindow", 2, 5, 6, 4, 2, {1, 1, 2, 2, 1, 1, 0, 0}, 0},
            {"Uneven", 2, 9, 8, 5, 4, uneven_geometry(), 1}};
    } // namespace Test
} // namespace SushiBLAS
