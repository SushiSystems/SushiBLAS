/**************************************************************************/
/* test_syr.cpp                                                           */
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
 * @file test_syr.cpp
 * @brief Tests the SYCL syr against the reference syr on the host device.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/syr.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/syr.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Names a row after its layout and its triangle.
        static std::string row_name(const ::testing::TestParamInfo<std::tuple<bool, bool>>& info)
        {
            return layout_uplo_label(std::get<0>(info.param), std::get<1>(info.param));
        }

        /// @brief Runs syr on the host CPU queue, one layout and triangle at a time.
        class Medium_SYCLSyr : public HostDeviceTest, public ::testing::WithParamInterface<std::tuple<bool, bool>>
        {

        };

        /// @brief Tests that the SYCL syr matches the reference for one layout and triangle.
        TEST_P(Medium_SYCLSyr, MatchesTheReference)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool upper = std::get<1>(GetParam());
            const int64_t n = 43;
            const std::vector<double> x = small_integers<double>(n, 2);
            const SharedArray<double> device_x(queue(), x);
            std::vector<double> a = small_integers<double>(n * n, 1);
            SharedArray<double> device_a(queue(), a);

            Kernels::SYCL::syr(queue(), layout, uplo_of(upper), n, 2.0, device_x.get(),
                               1, device_a.get(), n, {}).wait();
            Kernels::Reference::syr(layout, uplo_of(upper), n, 2.0, x.data(), 1, a.data(),
                                    n);

            EXPECT_EQ(device_a.values(), a);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsAndTriangles, Medium_SYCLSyr,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()), row_name);

        /// @brief Runs syr_rows over rows [5, 19) on the host CPU queue, one layout and triangle at a time.
        class Medium_SYCLSyrRows : public HostDeviceTest,
                                   public ::testing::WithParamInterface<std::tuple<bool, bool>>
        {

        };

        /**
         * @brief Tests that syr_rows over [5, 19) writes the reference's elements of the triangle
         *        in those rows and leaves every other element as it was.
         */
        TEST_P(Medium_SYCLSyrRows, APartWritesExactlyItsRows)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool upper = std::get<1>(GetParam());
            const int64_t n = 43;
            const int64_t first = 5;
            const int64_t last = 19;
            const std::vector<double> x = small_integers<double>(n, 2);
            const SharedArray<double> device_x(queue(), x);
            const std::vector<double> before = small_integers<double>(n * n, 1);
            std::vector<double> whole = before;
            SharedArray<double> device_a(queue(), before);

            Kernels::SYCL::syr_rows(queue(), layout, uplo_of(upper), n, 2.0, device_x.get(), 1,
                                    device_a.get(), n, Kernels::SYCL::RowRange{first, last - first},
                                    {}).wait();
            Kernels::Reference::syr(layout, uplo_of(upper), n, 2.0, x.data(), 1, whole.data(), n);

            const std::vector<double> part = device_a.values();
            for (int64_t i = 0; i < n; ++i)
                for (int64_t j = 0; j < n; ++j)
                {
                    const std::size_t at = static_cast<std::size_t>(
                        layout == Core::Layout::RowMajor ? i * n + j : j * n + i);
                    const bool inside = i >= first && i < last;
                    EXPECT_EQ(part[at], inside ? whole[at] : before[at]) << "(" << i << ", " << j << ")";
                }
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsAndTriangles, Medium_SYCLSyrRows,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()), row_name);
    } // namespace Test
} // namespace SushiBLAS
