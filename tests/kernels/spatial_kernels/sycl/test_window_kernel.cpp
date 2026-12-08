/**************************************************************************/
/* test_window_kernel.cpp                                                 */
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
 * @file test_window_kernel.cpp
 * @brief Tests that window_kernel folds each home cell's window through its combine on the host device.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_walk.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_combine.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_kernel.hpp>
#include <SushiBLAS/spatial_kernels/window_split.hpp>
#include <SushiBLAS/spatial_kernels/sycl/pool_max.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_dot.hpp>
#include <SushiBLAS/spatial_kernels/reference/pool_max.hpp>
#include <SushiBLAS/spatial_kernels/reference/window_dot.hpp>

#include "../nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace Indexing = Kernels::Indexing;
        namespace KS = Kernels::SYCL;

        /// @brief Runs window_kernel on the host CPU queue.
        class Medium_SYCLWindowKernel : public HostDeviceTest
        {
            protected:
                /** @brief Returns the 1 x 3 x 3 x 1 span read by a 2 x 2 window of stride 1. */
                [[nodiscard]] static Spatial::WindowSpan two_by_two_over_three_by_three()
                {
                    Spatial::ConvGeometry g;
                    g.kernel_h = 2;
                    g.kernel_w = 2;
                    return nhwc_span(1, 3, 3, 1, g, 0);
                }
        };

        /**
         * @brief Tests that every output cell holds the sum of its 2 x 2 window.
         *
         * The input is 1..9 row by row, so the windows sum to 1+2+4+5, 2+3+5+6, 4+5+7+8 and 5+6+8+9.
         */
        TEST_F(Medium_SYCLWindowKernel, AGatherWalkSumsEveryWindowIntoItsOutputCell)
        {
            const Spatial::WindowSpan span = two_by_two_over_three_by_three();
            const SharedArray<float> src(queue(), std::vector<float>{1, 2, 3, 4, 5, 6, 7, 8, 9});
            SharedArray<float> dst(queue(), std::vector<float>(4, 0.0f));

            KS::window_kernel(queue(), Indexing::GatherWalk(span),
                              KS::WindowSum<float>(src.get(), Indexing::input_strides(span),
                                                   dst.get(), Indexing::output_strides(span)),
                              {}).wait();

            EXPECT_EQ(dst.values(), (std::vector<float>{12.0f, 16.0f, 24.0f, 28.0f}));
        }

        TEST_F(Medium_SYCLWindowKernel, AWalkWithNoCellsWritesNothing)
        {
            Spatial::WindowSpan span = two_by_two_over_three_by_three();
            span.batch = 0;
            const SharedArray<float> src(queue(), std::vector<float>(9, 1.0f));
            SharedArray<float> dst(queue(), std::vector<float>(4, -1.0f));

            KS::window_kernel(queue(), Indexing::GatherWalk(span),
                              KS::WindowSum<float>(src.get(), Indexing::input_strides(span),
                                                   dst.get(), Indexing::output_strides(span)),
                              {}).wait();

            EXPECT_EQ(dst.values(), (std::vector<float>(4, -1.0f)));
        }

        namespace
        {
            /// @brief Batch entries of the part tests.
            constexpr int64_t K_PART_BATCH = 4;

            /// @brief The entries a part covers: [1, 3).
            constexpr Kernels::BatchRange K_PART_ENTRIES{1, 2};

            /// @brief Elements of one output entry: 2 x 2 windows of 2 channels.
            constexpr std::size_t K_PART_ENTRY_OUT = 8;

            /** @brief Returns four 3 x 3 x 2 entries read by a 2 x 2 window of stride 1. */
            [[nodiscard]] Spatial::WindowSpan part_span()
            {
                Spatial::ConvGeometry g;
                g.kernel_h = 2;
                g.kernel_w = 2;
                return nhwc_span(K_PART_BATCH, 3, 3, 2, g, 0);
            }

            /** @brief Returns 72 distinct inputs, some negative, so every window has one maximum. */
            [[nodiscard]] std::vector<float> part_input()
            {
                std::vector<float> values(72);
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = static_cast<float>((static_cast<int64_t>(i) * 37) % 71) - 30.0f;
                return values;
            }

            /** @brief Returns whether element i of an output lies in an entry of K_PART_ENTRIES. */
            [[nodiscard]] bool in_part(std::size_t i)
            {
                const int64_t entry = static_cast<int64_t>(i / K_PART_ENTRY_OUT);
                return entry >= K_PART_ENTRIES.first && entry < K_PART_ENTRIES.first + K_PART_ENTRIES.count;
            }
        } // namespace

        /** @brief Tests that a pool_max part writes exactly its entries, equal to the reference there. */
        TEST_F(Medium_SYCLWindowKernel, APoolMaxPartWritesOnlyItsEntries)
        {
            const Spatial::WindowSpan span = part_span();
            const std::vector<float> input = part_input();
            const std::size_t outputs = static_cast<std::size_t>(span.output_elements());

            std::vector<float> expected(outputs);
            std::vector<int64_t> expected_indices(outputs);
            Kernels::Reference::pool_max<float>(span, input.data(), expected.data(), expected_indices.data());

            const SharedArray<float> src(queue(), input);
            SharedArray<float> dst(queue(), std::vector<float>(outputs, -7.0f));
            SharedArray<int64_t> indices(queue(), std::vector<int64_t>(outputs, -9));

            KS::pool_max<float>(queue(), span, src.get(), dst.get(), indices.get(), K_PART_ENTRIES, {}).wait();

            const std::vector<float> got = dst.values();
            const std::vector<int64_t> got_indices = indices.values();
            for (std::size_t i = 0; i < outputs; ++i)
            {
                EXPECT_EQ(got[i], in_part(i) ? expected[i] : -7.0f) << "element " << i;
                EXPECT_EQ(got_indices[i], in_part(i) ? expected_indices[i] : -9) << "element " << i;
            }
        }

        /** @brief Tests that a window_dot part writes exactly its entries, equal to the reference there. */
        TEST_F(Medium_SYCLWindowKernel, AWindowDotPartWritesOnlyItsEntries)
        {
            const Spatial::WindowSpan span = part_span();
            const std::vector<float> input = part_input();
            const std::vector<float> weights{1, -2, 3, 0.5f, -1, 2, 0.25f, 4};
            const Spatial::TapSpan taps{4, 2, 1};
            const std::size_t outputs = static_cast<std::size_t>(span.output_elements());

            std::vector<float> expected(outputs);
            Kernels::Reference::window_dot<float>(span, taps, input.data(), weights.data(), expected.data());

            const SharedArray<float> src(queue(), input);
            const SharedArray<float> tap_values(queue(), weights);
            SharedArray<float> dst(queue(), std::vector<float>(outputs, -7.0f));

            KS::window_dot<float>(queue(), span, taps, src.get(), tap_values.get(), dst.get(), K_PART_ENTRIES,
                                  {}).wait();

            const std::vector<float> got = dst.values();
            for (std::size_t i = 0; i < outputs; ++i)
                EXPECT_EQ(got[i], in_part(i) ? expected[i] : -7.0f) << "element " << i;
        }
    } // namespace Test
} // namespace SushiBLAS
