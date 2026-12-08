/**************************************************************************/
/* test_tbmv.cpp                                                          */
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
 * @file test_tbmv.cpp
 * @brief Tests the SYCL tbmv against the reference tbmv for every flag on the host device.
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

#include <SushiBLAS/blas_kernels/reference/level2/tbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tbmv.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Names a row after its layout, triangle, transpose and diagonal.
        static std::string row_name(const ::testing::TestParamInfo<std::tuple<bool, bool, bool, bool>>& info)
        {
            return triangular_label(std::get<0>(info.param), std::get<1>(info.param),
                                    std::get<2>(info.param), std::get<3>(info.param));
        }

        /// @brief Runs tbmv on the host CPU queue, one layout, triangle, transpose and diagonal at a time.
        class Medium_SYCLTbmv : public HostDeviceTest, public ::testing::WithParamInterface<std::tuple<bool, bool, bool, bool>>
        {

        };

        /// @brief Tests that the SYCL tbmv matches the reference for one layout, triangle, transpose and diagonal.
        TEST_P(Medium_SYCLTbmv, MatchesTheReference)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool upper = std::get<1>(GetParam());
            const bool transposed = std::get<2>(GetParam());
            const bool unit = std::get<3>(GetParam());
            const int64_t n = 44;
            const int64_t k = 3;
            const int64_t ld = k + 1;
            const std::vector<double> band = small_integers<double>(n * ld, 1);
            const SharedArray<double> device_band(queue(), band);
            SharedArray<double> work(queue(), static_cast<std::size_t>(n));
            std::vector<double> x = small_integers<double>(n, 2);
            SharedArray<double> device_x(queue(), x);

            Kernels::SYCL::tbmv(queue(), layout, uplo_of(upper),
                                transpose_of(transposed), diag_of(unit), n, k,
                                device_band.get(), ld, device_x.get(), 1,
                                work.get(), {}).wait();
            Kernels::Reference::tbmv(layout, uplo_of(upper),
                                     transpose_of(transposed), diag_of(unit), n,
                                     k, band.data(), ld, x.data(), 1);

            EXPECT_EQ(device_x.values(), x);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsTrianglesTransposesAndDiagonals, Medium_SYCLTbmv,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool(), ::testing::Bool()),
                                 row_name);

        /// @brief Runs tbmv on a strided x on the host CPU queue.
        class Medium_SYCLTbmvStride : public HostDeviceTest
        {

        };

        /// @brief Tests that tbmv on an x with a stride of 2 matches the reference and leaves the gaps alone.
        TEST_F(Medium_SYCLTbmvStride, MatchesTheReferenceOnAStridedVector)
        {
            const int64_t n = 44;
            const int64_t k = 3;
            const int64_t ld = k + 1;
            const std::vector<double> band = small_integers<double>(n * ld, 1);
            const SharedArray<double> device_band(queue(), band);
            SharedArray<double> work(queue(), static_cast<std::size_t>(n));
            std::vector<double> x = small_integers<double>(2 * n, 2);
            SharedArray<double> device_x(queue(), x);

            Kernels::SYCL::tbmv(queue(), Core::Layout::RowMajor, Core::Uplo::Upper,
                                Core::Transpose::Trans, Core::Diag::NonUnit, n, k,
                                device_band.get(), ld, device_x.get(), 2, work.get(), {}).wait();
            Kernels::Reference::tbmv(Core::Layout::RowMajor, Core::Uplo::Upper,
                                     Core::Transpose::Trans, Core::Diag::NonUnit, n, k,
                                     band.data(), ld, x.data(), 2);

            EXPECT_EQ(device_x.values(), x);
        }

        /// @brief Names a row after its flags and its order.
        static std::string order_row_name(
            const ::testing::TestParamInfo<std::tuple<bool, bool, bool, bool, int64_t>>& info)
        {
            return triangular_label(std::get<0>(info.param), std::get<1>(info.param),
                                    std::get<2>(info.param), std::get<3>(info.param)) +
                   "Order" + std::to_string(static_cast<std::size_t>(std::get<4>(info.param)));
        }

        /// @brief Runs tbmv on the host CPU queue over orders that leave partial row blocks.
        class Medium_SYCLTbmvOrders
            : public HostDeviceTest,
              public ::testing::WithParamInterface<std::tuple<bool, bool, bool, bool, int64_t>>
        {

        };

        /// @brief Tests that tbmv overwrites a strided x in place as the reference does, gaps untouched, at every order.
        TEST_P(Medium_SYCLTbmvOrders, OverwritesAStridedXInPlaceAsTheReferenceDoes)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool upper = std::get<1>(GetParam());
            const bool transposed = std::get<2>(GetParam());
            const bool unit = std::get<3>(GetParam());
            const int64_t n = std::get<4>(GetParam());
            const int64_t k = 5;
            const int64_t ld = k + 1;
            const std::vector<double> band = small_integers<double>(n * ld, 1);
            const SharedArray<double> device_band(queue(), band);
            SharedArray<double> work(queue(), static_cast<std::size_t>(n));
            std::vector<double> x = small_integers<double>(2 * n, 2);
            SharedArray<double> device_x(queue(), x);

            Kernels::SYCL::tbmv(queue(), layout, uplo_of(upper), transpose_of(transposed),
                                diag_of(unit), n, k, device_band.get(), ld, device_x.get(), 2,
                                work.get(), {}).wait();
            Kernels::Reference::tbmv(layout, uplo_of(upper), transpose_of(transposed),
                                     diag_of(unit), n, k, band.data(), ld, x.data(), 2);

            EXPECT_EQ(device_x.values(), x);
        }

        INSTANTIATE_TEST_SUITE_P(FlagsAndOrders, Medium_SYCLTbmvOrders,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Values(int64_t{1}, int64_t{31},
                                                                      int64_t{33}, int64_t{127},
                                                                      int64_t{129})),
                                 order_row_name);
    } // namespace Test
} // namespace SushiBLAS
