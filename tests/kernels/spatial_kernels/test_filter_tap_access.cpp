/**************************************************************************/
/* test_filter_tap_access.cpp                                             */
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
 * @file test_filter_tap_access.cpp
 * @brief Tests which element of a filter bank the tap access of a stride phase reads.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>

#include <SushiBLAS/spatial_kernels/filter_tap_access.hpp>
#include <SushiBLAS/spatial_kernels/stride_phase.hpp>
#include "nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Taps = Kernels::FilterTapAccess<Kernels::TapAxis::Rows>;

            /** @brief Returns the taps of phase (1, 1) of a 3 x 3 window of stride two. */
            Taps odd_phase_taps(int64_t channels, int64_t filters)
            {
                Spatial::ConvGeometry g;
                g.kernel_h = 3;
                g.kernel_w = 3;
                g.stride_h = 2;
                g.stride_w = 2;
                g.pad_top = 1;
                g.pad_left = 1;
                const Spatial::WindowSpan span = nhwc_span(1, 8, 8, channels, g, 1);
                return Kernels::phase_taps(span, Kernels::stride_phase_of(span, 3), filters);
            }
        } // namespace

        TEST(Small_FilterTapAccess, ALineIsATapOfThePhaseAndAFilter)
        {
            // Line (1 * 2 + 0) * 4 + 3 is tap (2, 0) of filter 3: 45 a filter, 15 a tap row.
            const Taps taps = odd_phase_taps(5, 4);

            EXPECT_EQ(taps.offset(11, 2), 3 * 45 + 2 * 15 + 0 * 5 + 2);
        }

        TEST(Small_FilterTapAccess, TheTransposeReadsRowsAsColumns)
        {
            const Taps taps = odd_phase_taps(5, 4);

            EXPECT_EQ(taps.transposed().offset(2, 11), taps.offset(11, 2));
        }

        TEST(Small_FilterTapAccess, TheRunsLieAlongTheInputChannels)
        {
            EXPECT_EQ(Kernels::GemmOperandTraits<Taps>::K_RUNS, Kernels::OperandRuns::AlongRows);
            EXPECT_EQ(Kernels::GemmOperandTraits<Taps::Transposed>::K_RUNS,
                      Kernels::OperandRuns::AlongColumns);
        }

        TEST(Small_FilterTapAccess, AMultipleOfFourChannelsHoldsWholeRuns)
        {
            EXPECT_TRUE(odd_phase_taps(8, 4).holds_whole_runs(8));
            EXPECT_FALSE(odd_phase_taps(5, 4).holds_whole_runs(4));
        }
    } // namespace Test
} // namespace SushiBLAS
