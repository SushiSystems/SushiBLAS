/**************************************************************************/
/* test_gbmv.cpp                                                          */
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
 * @file test_gbmv.cpp
 * @brief Tests the SYCL gbmv against the reference gbmv on the host device.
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

#include <SushiBLAS/blas_kernels/reference/level2/gbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/gbmv.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Names a row after its layout and its transpose.
        static std::string row_name(const ::testing::TestParamInfo<std::tuple<bool, bool>>& info)
        {
            return layout_transpose_label(std::get<0>(info.param), std::get<1>(info.param));
        }

        /// @brief Runs gbmv on the host CPU queue, one layout and transpose at a time.
        class Medium_SYCLGbmv : public HostDeviceTest,
                                public ::testing::WithParamInterface<std::tuple<bool, bool>>
        {

        };

        /// @brief Tests that the SYCL gbmv matches the reference in one layout and transpose.
        TEST_P(Medium_SYCLGbmv, MatchesTheReferenceInEveryLayoutAndTranspose)
        {
            // Every operand is a small integer, so both kernels compute without rounding.
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool transposed = std::get<1>(GetParam());
            const int64_t m = 41;
            const int64_t n = 29;
            const int64_t kl = 3;
            const int64_t ku = 5;
            const int64_t ld = kl + ku + 1;
            const int64_t lines = (layout == Core::Layout::ColumnMajor) ? n : m;
            const std::vector<double> band = small_integers<double>(lines * ld, 1);
            const SharedArray<double> device_band(queue(), band);
            const std::vector<double> x = small_integers<double>(transposed ? m : n, 2);
            std::vector<double> y = small_integers<double>(transposed ? n : m, 3);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);

            Kernels::SYCL::gbmv(queue(), layout, transpose_of(transposed), m, n, kl, ku, 2.0,
                                device_band.get(), ld, device_x.get(), 1, -1.0, device_y.get(), 1,
                                {}).wait();
            Kernels::Reference::gbmv(layout, transpose_of(transposed), m, n, kl, ku, 2.0,
                                     band.data(), ld, x.data(), 1, -1.0, y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsAndTransposes, Medium_SYCLGbmv,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()), row_name);

        /// @brief Runs gbmv_rows over rows [7, 23) on the host CPU queue, one layout and transpose at a time.
        class Medium_SYCLGbmvRows : public HostDeviceTest,
                                    public ::testing::WithParamInterface<std::tuple<bool, bool>>
        {

        };

        /**
         * @brief Tests that gbmv_rows over [7, 23) writes the reference's entries of y there and
         *        leaves every other entry as it was.
         */
        TEST_P(Medium_SYCLGbmvRows, APartWritesExactlyItsRows)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool transposed = std::get<1>(GetParam());
            const int64_t m = 41;
            const int64_t n = 29;
            const int64_t kl = 3;
            const int64_t ku = 5;
            const int64_t ld = kl + ku + 1;
            const int64_t first = 7;
            const int64_t last = 23;
            const int64_t lines = (layout == Core::Layout::ColumnMajor) ? n : m;
            const std::vector<double> band = small_integers<double>(lines * ld, 1);
            const SharedArray<double> device_band(queue(), band);
            const std::vector<double> x = small_integers<double>(transposed ? m : n, 2);
            const std::vector<double> before = small_integers<double>(transposed ? n : m, 3);
            std::vector<double> whole = before;
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), before);

            Kernels::SYCL::gbmv_rows(queue(), layout, transpose_of(transposed), m, n, kl, ku, 2.0,
                                     device_band.get(), ld, device_x.get(), 1, -1.0,
                                     device_y.get(), 1, Kernels::SYCL::RowRange{first, last - first},
                                     {}).wait();
            Kernels::Reference::gbmv(layout, transpose_of(transposed), m, n, kl, ku, 2.0,
                                     band.data(), ld, x.data(), 1, -1.0, whole.data(), 1);

            const std::vector<double> part = device_y.values();
            for (std::size_t row = 0; row < part.size(); ++row)
            {
                const bool inside = static_cast<int64_t>(row) >= first && static_cast<int64_t>(row) < last;
                EXPECT_EQ(part[row], inside ? whole[row] : before[row]) << "row " << row;
            }
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsAndTransposes, Medium_SYCLGbmvRows,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()), row_name);
    } // namespace Test
} // namespace SushiBLAS
