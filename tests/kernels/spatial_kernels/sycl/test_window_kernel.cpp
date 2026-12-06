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
    } // namespace Test
} // namespace SushiBLAS
