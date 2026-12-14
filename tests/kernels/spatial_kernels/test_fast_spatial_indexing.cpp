/**************************************************************************/
/* test_fast_spatial_indexing.cpp                                         */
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
 * @file test_fast_spatial_indexing.cpp
 * @brief Tests BilinearScale::tap_fast and Im2colSplit against their division oracles without a device.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/spatial_kernels/bilinear_taps.hpp>
#include <SushiBLAS/spatial_kernels/im2col_index.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tests that Bilinear::tap_fast matches Bilinear::tap across scale and boundary indices. */
        TEST(Small_FastSpatialIndexing, BilinearTapFastMatchesReferenceTap)
        {
            const auto sc = Kernels::Bilinear::BilinearScale<double>::make(3);
            const auto ref0 = Kernels::Bilinear::tap<double>(0, 3, 5);
            const auto fast0 = Kernels::Bilinear::tap_fast<double>(0, sc, 5);
            EXPECT_EQ(fast0.low, ref0.low);
            EXPECT_EQ(fast0.high, ref0.high);
            EXPECT_DOUBLE_EQ(fast0.weight, ref0.weight);

            const auto ref7 = Kernels::Bilinear::tap<double>(7, 3, 5);
            const auto fast7 = Kernels::Bilinear::tap_fast<double>(7, sc, 5);
            EXPECT_EQ(fast7.low, ref7.low);
            EXPECT_EQ(fast7.high, ref7.high);
            EXPECT_DOUBLE_EQ(fast7.weight, ref7.weight);

            const auto ref14 = Kernels::Bilinear::tap<double>(14, 3, 5);
            const auto fast14 = Kernels::Bilinear::tap_fast<double>(14, sc, 5);
            EXPECT_EQ(fast14.low, ref14.low);
            EXPECT_EQ(fast14.high, ref14.high);
            EXPECT_DOUBLE_EQ(fast14.weight, ref14.weight);
        }

        /** @brief Tests that Im2colSplit matches im2col_coord across window and tap coordinates. */
        TEST(Small_FastSpatialIndexing, Im2colSplitMatchesIm2colCoord)
        {
            constexpr int64_t K_PATCH = 27;
            constexpr int64_t K_CHANNELS = 3;
            constexpr int64_t K_KW = 3;
            constexpr int64_t K_OUT_H = 5;
            constexpr int64_t K_OUT_W = 7;

            const auto splitter =
                Kernels::Indexing::Im2colSplit::make(K_PATCH, K_CHANNELS, K_KW, K_OUT_H, K_OUT_W);
            const int64_t flat = 13 * K_PATCH + 19;
            const auto ref =
                Kernels::Indexing::im2col_coord(flat, K_PATCH, K_CHANNELS, K_KW, K_OUT_H, K_OUT_W);
            const auto got = splitter.split(flat);

            EXPECT_EQ(got.row, ref.row);
            EXPECT_EQ(got.col, ref.col);
            EXPECT_EQ(got.window.n, ref.window.n);
            EXPECT_EQ(got.window.h_o, ref.window.h_o);
            EXPECT_EQ(got.window.w_o, ref.window.w_o);
            EXPECT_EQ(got.tap.r, ref.tap.r);
            EXPECT_EQ(got.tap.s, ref.tap.s);
            EXPECT_EQ(got.tap.c, ref.tap.c);
            EXPECT_TRUE(splitter.use_32);
        }

        /** @brief Tests that tight bilinear support bounds cover every output with non-zero weight. */
        TEST(Small_FastSpatialIndexing, BilinearTightBoundsCoverEveryActiveOutput)
        {
            constexpr int64_t K_IN = 6;
            for (const int64_t scale : {1, 2, 3, 4})
            {
                const int64_t out_n = K_IN * scale;
                const auto sc = Kernels::Bilinear::BilinearScale<double>::make(scale);
                for (int64_t idx = 0; idx < K_IN; ++idx)
                {
                    const int64_t first = Kernels::Bilinear::first_active_output(idx, scale);
                    const int64_t end =
                        (idx == K_IN - 1) ? out_n
                                          : Kernels::Bilinear::end_active_output(idx, scale, out_n);
                    for (int64_t o = 0; o < out_n; ++o)
                    {
                        const double w =
                            Kernels::Bilinear::axis_weight(Kernels::Bilinear::tap_fast<double>(o, sc, K_IN), idx);
                        if (o < first || o >= end)
                            EXPECT_DOUBLE_EQ(w, 0.0);
                    }
                }
            }
        }
    } // namespace Test
} // namespace SushiBLAS
