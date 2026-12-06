/**************************************************************************/
/* test_strided_map.cpp                                                   */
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
 * @file test_strided_map.cpp
 * @brief Tests the strided and contiguous forms of strided_map on the test device.
 * @author Mustafa Garip
 */

#include <array>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/launch/element_view.hpp>
#include <SushiBLAS/launch/strided_map.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tests that a strided map writes a transposed view through its strides. */
        TEST(Medium_StridedMap, AStridedMapWritesThroughTheOutputStrides)
        {
            sycl::queue& q = TestEnvironment::queue();
            SharedArray<float> in(q, 6);
            SharedArray<float> out(q, 6);
            const std::array<float, 6> values{0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f};
            std::copy(values.begin(), values.end(), in.get());

            // in is 2 x 3 row-major; out holds the same matrix column-major.
            const auto source = Launch::strided_view<const float, 2>(in.get(), {2, 3}, {3, 1});
            const auto target = Launch::strided_view<float, 2>(out.get(), {2, 3}, {1, 2});
            q.submit([&](sycl::handler& h)
            {
                Launch::strided_map(h, q, target, [](float x) { return x; }, source);
            }).wait();

            const std::array<float, 6> want{0.0f, 3.0f, 1.0f, 4.0f, 2.0f, 5.0f};
            std::array<float, 6> got{};
            std::copy_n(out.get(), got.size(), got.begin());
            EXPECT_EQ(got, want);
        }

        /** @brief Tests that a zero-stride source broadcasts one row over every row of the output. */
        TEST(Medium_StridedMap, AZeroStrideSourceBroadcastsOverItsAxis)
        {
            sycl::queue& q = TestEnvironment::queue();
            SharedArray<float> row(q, 3);
            SharedArray<float> out(q, 6);
            const std::array<float, 3> values{1.0f, 2.0f, 4.0f};
            std::copy(values.begin(), values.end(), row.get());

            const auto source = Launch::strided_view<const float, 2>(row.get(), {2, 3}, {0, 1});
            const auto target = Launch::strided_view<float, 2>(out.get(), {2, 3}, {3, 1});
            q.submit([&](sycl::handler& h)
            {
                Launch::strided_map(h, q, target, [](float x) { return x * 2.0f; }, source);
            }).wait();

            const std::array<float, 6> want{2.0f, 4.0f, 8.0f, 2.0f, 4.0f, 8.0f};
            std::array<float, 6> got{};
            std::copy_n(out.get(), got.size(), got.begin());
            EXPECT_EQ(got, want);
        }

        /** @brief Tests that the flat 2D launch broadcasts a column over every column of the output. */
        TEST(Medium_StridedMap, TheFlat2dLaunchCoversEveryPosition)
        {
            sycl::queue& q = TestEnvironment::queue();
            SharedArray<float> column(q, 2);
            SharedArray<float> out(q, 6);
            const std::array<float, 2> values{3.0f, 5.0f};
            std::copy(values.begin(), values.end(), column.get());

            const auto source = Launch::strided_view<const float, 2>(column.get(), {2, 3}, {1, 0});
            const auto target = Launch::strided_view<float, 2>(out.get(), {2, 3}, {3, 1});
            q.submit([&](sycl::handler& h)
            {
                Launch::strided_map<Launch::CoordinateLaunch::Flat2D>(
                    h, q, target, [](float x) { return x + 1.0f; }, source);
            }).wait();

            const std::array<float, 6> want{4.0f, 4.0f, 4.0f, 6.0f, 6.0f, 6.0f};
            std::array<float, 6> got{};
            std::copy_n(out.get(), got.size(), got.begin());
            EXPECT_EQ(got, want);
        }

        /** @brief Tests that the contiguous form adds two arrays element by element. */
        TEST(Medium_StridedMap, TheContiguousFormMapsEveryElement)
        {
            sycl::queue& q = TestEnvironment::queue();
            SharedArray<float> a(q, 5);
            SharedArray<float> b(q, 5);
            SharedArray<float> out(q, 5);
            const std::array<float, 5> first{0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
            std::copy(first.begin(), first.end(), a.get());
            std::fill_n(b.get(), 5, 10.0f);

            q.submit([&](sycl::handler& h)
            {
                Launch::strided_map(h, q, Launch::contiguous_view(out.get(), 5),
                                    [](float x, float y) { return x + y; },
                                    Launch::contiguous_view<const float>(a.get(), 5),
                                    Launch::contiguous_view<const float>(b.get(), 5));
            }).wait();

            const std::array<float, 5> want{10.0f, 11.0f, 12.0f, 13.0f, 14.0f};
            std::array<float, 5> got{};
            std::copy_n(out.get(), got.size(), got.begin());
            EXPECT_EQ(got, want);
        }

        /** @brief Tests that the strided in-place zip swaps every other element and leaves the gaps. */
        TEST(Medium_StridedMap, TheStridedZipUpdatesEveryOperandThroughItsStride)
        {
            sycl::queue& q = TestEnvironment::queue();
            SharedArray<float> x(q, 4);
            SharedArray<float> y(q, 2);
            const std::array<float, 4> x_values{1.0f, 9.0f, 2.0f, 9.0f};
            const std::array<float, 2> y_values{5.0f, 6.0f};
            std::copy(x_values.begin(), x_values.end(), x.get());
            std::copy(y_values.begin(), y_values.end(), y.get());

            q.submit([&](sycl::handler& h)
            {
                Launch::strided_zip_inplace(h, q, [](float& a, float& b) { std::swap(a, b); },
                                            Launch::strided_view<float, 1>(x.get(), {2}, {2}),
                                            Launch::strided_view<float, 1>(y.get(), {2}, {1}));
            }).wait();

            const std::array<float, 4> want_x{5.0f, 9.0f, 6.0f, 9.0f};
            const std::array<float, 2> want_y{1.0f, 2.0f};
            std::array<float, 4> got_x{};
            std::array<float, 2> got_y{};
            std::copy_n(x.get(), got_x.size(), got_x.begin());
            std::copy_n(y.get(), got_y.size(), got_y.begin());
            EXPECT_EQ(got_x, want_x);
            EXPECT_EQ(got_y, want_y);
        }

        /** @brief Tests that the contiguous in-place zip updates both arrays element by element. */
        TEST(Medium_StridedMap, TheContiguousZipUpdatesEveryElementOfEachArray)
        {
            sycl::queue& q = TestEnvironment::queue();
            SharedArray<float> x(q, 5);
            SharedArray<float> y(q, 5);
            const std::array<float, 5> first{0.0f, 1.0f, 2.0f, 3.0f, 4.0f};
            std::copy(first.begin(), first.end(), x.get());
            std::fill_n(y.get(), 5, 10.0f);

            q.submit([&](sycl::handler& h)
            {
                Launch::strided_zip_inplace(h, q, [](float& a, float& b)
                {
                    const float sum = a + b;
                    b = a;
                    a = sum;
                }, Launch::contiguous_view(x.get(), 5), Launch::contiguous_view(y.get(), 5));
            }).wait();

            const std::array<float, 5> want_x{10.0f, 11.0f, 12.0f, 13.0f, 14.0f};
            std::array<float, 5> got_x{};
            std::array<float, 5> got_y{};
            std::copy_n(x.get(), got_x.size(), got_x.begin());
            std::copy_n(y.get(), got_y.size(), got_y.begin());
            EXPECT_EQ(got_x, want_x);
            EXPECT_EQ(got_y, first);
        }
    } // namespace Test
} // namespace SushiBLAS
