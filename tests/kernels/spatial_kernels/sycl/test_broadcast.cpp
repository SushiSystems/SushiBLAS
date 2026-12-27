/**************************************************************************/
/* test_broadcast.cpp                                                     */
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
 * @file test_broadcast.cpp
 * @brief Tests the SYCL affine, broadcast and layout conversion against the reference.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/host_device/held_event.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/spatial_kernels/reference/broadcast.hpp>
#include <SushiBLAS/spatial_kernels/sycl/broadcast.hpp>
#include "../nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Converts batch images of 2 x 2 x 3 from channels-last to channels-first on queue and by the reference. */
            void expect_the_reference_planes(sycl::queue& queue, int64_t batch)
            {
                Spatial::WindowSpan span = nhwc_span(batch, 2, 2, 3, Spatial::ConvGeometry{}, 0);
                span.out_channel_stride = 4;
                span.out_col_stride = 1;
                span.out_row_stride = 2;
                const std::vector<float> x = small_integers<float>(span.input_elements(), 1);
                const SharedArray<float> device_x(queue, x);
                SharedArray<float> converted(queue, x.size());
                std::vector<float> expected(x.size());

                Kernels::SYCL::layout_convert(queue, span, device_x.get(), converted.get(),
                                              {}).wait();
                Kernels::Reference::layout_convert(span, x.data(), expected.data());

                EXPECT_EQ(converted.values(), expected);
            }

            /// @brief The images of one launch and one more.
            constexpr int64_t K_IMAGES = 65536;
        } // namespace

        /** @brief Runs the kernel on the host CPU queue. */
        class Medium_SYCLBroadcast : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLBroadcast, ChannelAffineMatchesTheReference)
        {
            // Every value is a small integer, so both kernels compute without rounding.
            const Spatial::WindowSpan span = nhwc_span(2, 5, 4, 3, Spatial::ConvGeometry{}, 0);
            const std::size_t outputs = static_cast<std::size_t>(span.output_elements());
            const std::vector<double> x = small_integers<double>(span.input_elements(), 1);
            const std::vector<double> gamma = small_integers<double>(3, 2);
            const std::vector<double> beta = small_integers<double>(3, 3);
            const SharedArray<double> device_x(queue(), x);
            const SharedArray<double> device_gamma(queue(), gamma);
            const SharedArray<double> device_beta(queue(), beta);
            SharedArray<double> affine(queue(), outputs);
            std::vector<double> expected(outputs);

            Kernels::SYCL::channel_affine(queue(), span, device_x.get(), device_gamma.get(),
                                          device_beta.get(), 1, 1, affine.get(), {}).wait();
            Kernels::Reference::channel_affine(span, x.data(), gamma.data(), beta.data(), 1, 1,
                                               expected.data());

            EXPECT_EQ(affine.values(), expected);
        }

        TEST_F(Medium_SYCLBroadcast, BroadcastSpatialMatchesTheReference)
        {
            // Every value is a small integer, so both kernels compute without rounding.
            const Spatial::WindowSpan span = nhwc_span(2, 5, 4, 3, Spatial::ConvGeometry{}, 0);
            const std::size_t outputs = static_cast<std::size_t>(span.output_elements());
            const std::vector<double> per_channel = small_integers<double>(6, 4);
            const SharedArray<double> device_per_channel(queue(), per_channel);
            SharedArray<double> broadcast(queue(), outputs);
            std::vector<double> expected(outputs);

            Kernels::SYCL::broadcast_spatial(queue(), span, device_per_channel.get(), 3, 1,
                                             broadcast.get(), 2.0, {}).wait();
            Kernels::Reference::broadcast_spatial(span, per_channel.data(), 3, 1,
                                                  expected.data(), 2.0);

            EXPECT_EQ(broadcast.values(), expected);
        }

        TEST_F(Medium_SYCLBroadcast, LayoutConvertMatchesTheReference)
        {
            // Every value is a small integer, so both kernels compute without rounding.
            const Spatial::WindowSpan span = nhwc_span(2, 5, 4, 3, Spatial::ConvGeometry{}, 0);
            const std::size_t outputs = static_cast<std::size_t>(span.output_elements());
            const std::vector<double> x = small_integers<double>(span.input_elements(), 1);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> converted(queue(), outputs);
            std::vector<double> expected(outputs);

            Kernels::SYCL::layout_convert(queue(), span, device_x.get(), converted.get(),
                                          {}).wait();
            Kernels::Reference::layout_convert(span, x.data(), expected.data());

            EXPECT_EQ(converted.values(), expected);
        }

        TEST_F(Medium_SYCLBroadcast, LayoutConvertOfManyImagesMatchesTheReference)
        {
            expect_the_reference_planes(queue(), K_IMAGES);
        }

        TEST(Large_SYCLBroadcast, LayoutConvertOfManyImagesMatchesTheReference)
        {
            expect_the_reference_planes(TestEnvironment::queue(), K_IMAGES);
        }

        TEST_F(Medium_SYCLBroadcast, LayoutConvertOfNoImageWaitsForItsDependencies)
        {
            const Spatial::WindowSpan span = nhwc_span(0, 5, 4, 3, Spatial::ConvGeometry{}, 0);
            HeldEvent held(queue());

            sycl::event converted = Kernels::SYCL::layout_convert<float>(
                queue(), span, nullptr, nullptr, {held.event()});
            const bool complete_before = is_complete(converted);
            held.release();
            converted.wait();

            EXPECT_FALSE(complete_before);
            EXPECT_TRUE(is_complete(held.event()));
        }
    } // namespace Test
} // namespace SushiBLAS
