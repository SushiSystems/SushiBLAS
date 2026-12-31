/**************************************************************************/
/* test_stride_phase.cpp                                                  */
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
 * @file test_stride_phase.cpp
 * @brief Tests that the stride phases of an axis hold each pair of a pixel and an output that reads
 *        it once.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>
#include <set>
#include <string>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial_kernels/stride_phase.hpp>

#include "nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds one read of an axis as `{pixel, tap, output}`. */
            using AxisRead = std::array<int64_t, 3>;

            /** @brief Holds the window of one axis. */
            struct AxisRow
            {
                const char* name; /**< The row's suffix. */
                int64_t in;       /**< Pixels. */
                int64_t kernel;   /**< Taps. */
                int64_t stride;   /**< Pixels between two outputs. */
                int64_t dilation; /**< Pixels between two taps. */
                int64_t pad;      /**< Pixels before the first one. */
                int64_t out;      /**< Outputs. */
            };

            /** @brief Names a row by its name. */
            std::string axis_row_name(const ::testing::TestParamInfo<AxisRow>& info)
            {
                return info.param.name;
            }

            /** @brief Returns every read inside the axis, from the formula of the forward. */
            std::set<AxisRead> reads_by_formula(const AxisRow& axis)
            {
                std::set<AxisRead> reads;
                for (int64_t out = 0; out < axis.out; ++out)
                    for (int64_t tap = 0; tap < axis.kernel; ++tap)
                    {
                        const int64_t pixel = out * axis.stride - axis.pad + tap * axis.dilation;
                        if (pixel >= 0 && pixel < axis.in)
                            reads.insert({pixel, tap, out});
                    }
                return reads;
            }

            /** @brief Returns every read inside the axis that its phases name. */
            std::multiset<AxisRead> reads_by_phase(const AxisRow& axis)
            {
                std::multiset<AxisRead> reads;
                for (int64_t first = 0; first < axis.stride; ++first)
                {
                    const Kernels::StridePhase phase = Kernels::stride_phase(
                        axis.in, axis.kernel, axis.stride, axis.dilation, axis.pad, first);
                    for (int64_t p = 0; p < phase.pixels; ++p)
                        for (int64_t t = 0; t < phase.taps; ++t)
                        {
                            const int64_t out = phase.origin + p + phase.spread * t;
                            if (out >= 0 && out < axis.out)
                                reads.insert({phase.phase + axis.stride * p,
                                              phase.first_tap + phase.tap_step * t, out});
                        }
                }
                return reads;
            }
        } // namespace

        /** @brief Compares the phases of one axis with the forward's formula. */
        class Small_StridePhaseReads : public ::testing::TestWithParam<AxisRow>
        {

        };

        TEST_P(Small_StridePhaseReads, HoldEachReadOfTheForwardOnce)
        {
            const std::set<AxisRead> expected = reads_by_formula(GetParam());

            EXPECT_EQ(reads_by_phase(GetParam()),
                      std::multiset<AxisRead>(expected.begin(), expected.end()));
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_StridePhaseReads,
            ::testing::Values(AxisRow{"DenseWindow", 7, 3, 1, 1, 1, 7},
                              AxisRow{"StrideTwo", 8, 3, 2, 1, 1, 4},
                              AxisRow{"StrideThreeOfTwoTaps", 9, 2, 3, 1, 0, 3},
                              AxisRow{"DilationTwo", 9, 3, 1, 2, 2, 9},
                              AxisRow{"StrideAndDilationTwo", 9, 3, 2, 2, 1, 4},
                              AxisRow{"StrideFourDilationSix", 24, 4, 4, 6, 3, 3}),
            axis_row_name);

        TEST(Small_StridePhase, AStrideOfTwoSplitsThreeTapsIntoOneAndTwo)
        {
            // Output o reads pixels 2 * o - 1 .. 2 * o + 1: an even pixel is always tap 1.
            const Kernels::StridePhase even = Kernels::stride_phase(5, 3, 2, 1, 1, 0);
            const Kernels::StridePhase odd = Kernels::stride_phase(5, 3, 2, 1, 1, 1);

            EXPECT_EQ(even.pixels, 3);
            EXPECT_EQ(even.taps, 1);
            EXPECT_EQ(even.first_tap, 1);
            EXPECT_EQ(odd.pixels, 2);
            EXPECT_EQ(odd.taps, 2);
            EXPECT_EQ(odd.first_tap, 0);
        }

        TEST(Small_StridePhase, APixelBetweenTwoOneTapWindowsHasNoTap)
        {
            EXPECT_EQ(Kernels::stride_phase(6, 1, 2, 1, 0, 1).taps, 0);
        }

        TEST(Small_StridePhase, AnAxisShorterThanItsStrideHasPhasesWithoutPixels)
        {
            EXPECT_EQ(Kernels::stride_phase(1, 3, 2, 1, 1, 1).pixels, 0);
        }

        TEST(Small_StridePhase, AnIndexCountsTheColumnPhasesFirst)
        {
            Spatial::ConvGeometry g;
            g.kernel_h = 3;
            g.kernel_w = 3;
            g.stride_h = 2;
            g.stride_w = 3;
            const Spatial::WindowSpan span = nhwc_span(1, 9, 9, 1, g, 0);

            // Phase 4 of 2 x 3 is row phase 1 and column phase 1.
            const Kernels::StridePhasePair phase = Kernels::stride_phase_of(span, 4);

            EXPECT_EQ(Kernels::stride_phase_count(g), 6);
            EXPECT_EQ(phase.h.phase, 1);
            EXPECT_EQ(phase.w.phase, 1);
        }
    } // namespace Test
} // namespace SushiBLAS
