/**************************************************************************/
/* test_window_dot.cpp                                                    */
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
 * @file test_window_dot.cpp
 * @brief Tests the SYCL window product and its backward against the reference ones.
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
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/spatial_kernels/reference/window_dot.hpp>
#include <SushiBLAS/spatial_kernels/sycl/window_dot.hpp>
#include "../nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Runs the kernel on the host CPU queue. */
        class Medium_SYCLWindowDot : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLWindowDot, ForwardMatchesTheReference)
        {
            // Every value is a small integer, so both kernels compute without rounding.
            const Spatial::WindowSpan span = nhwc_span(2, 9, 8, 3, uneven_geometry(), 1);
            const std::size_t outputs = static_cast<std::size_t>(span.output_elements());
            const Spatial::TapSpan taps{span.geometry.kernel_w * 3, 3, 1};
            const std::vector<double> x = small_integers<double>(span.input_elements(), 1);
            const std::vector<double> w = small_integers<double>(span.patch_elements(), 2);
            const SharedArray<double> device_x(queue(), x);
            const SharedArray<double> device_w(queue(), w);
            SharedArray<double> device_y(queue(), outputs);
            std::vector<double> y(outputs);

            Kernels::SYCL::window_dot(queue(), span, taps, device_x.get(), device_w.get(),
                                      device_y.get(), {}).wait();
            Kernels::Reference::window_dot(span, taps, x.data(), w.data(), y.data());

            EXPECT_EQ(device_y.values(), y);
        }

        TEST_F(Medium_SYCLWindowDot, BackwardMatchesTheReference)
        {
            // Every value is a small integer, so both kernels compute without rounding.
            const Spatial::WindowSpan span = nhwc_span(2, 9, 8, 3, uneven_geometry(), 1);
            const std::size_t inputs = static_cast<std::size_t>(span.input_elements());
            const Spatial::TapSpan taps{span.geometry.kernel_w * 3, 3, 1};
            const std::vector<double> w = small_integers<double>(span.patch_elements(), 2);
            const std::vector<double> dy = small_integers<double>(span.output_elements(), 3);
            const SharedArray<double> device_w(queue(), w);
            const SharedArray<double> device_dy(queue(), dy);
            SharedArray<double> device_dx(queue(), inputs);
            std::vector<double> dx(inputs);

            Kernels::SYCL::window_dot_backward(queue(), span, taps, device_dy.get(),
                                               device_w.get(), device_dx.get(), {}).wait();
            Kernels::Reference::window_dot_backward(span, taps, dy.data(), w.data(), dx.data());

            EXPECT_EQ(device_dx.values(), dx);
        }
    } // namespace Test
} // namespace SushiBLAS
