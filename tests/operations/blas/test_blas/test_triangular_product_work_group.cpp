/**************************************************************************/
/* test_triangular_product_work_group.cpp                               */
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
 * @file test_triangular_product_work_group.cpp
 * @brief Tests the SYCL tbmv and tpmv at an order that crosses a work-group boundary of the host
 *        device, for every layout, triangle, transpose and diagonal.
 * @author Mustafa Garip
 */

#include <tuple>
#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <algorithm>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/sycl/level2/tbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tpmv.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds the fewest rows the cases run, whatever the work-group size.
            constexpr int64_t K_LEAST_ORDER = 1031;

            /// @brief Holds the work-groups the order spans, one of them ragged.
            constexpr int64_t K_GROUPS = 3;

            /// @brief Holds the off-diagonals of the band case: wider than a CPU work-group.
            constexpr int64_t K_BAND = 70;

            /// @brief Holds what band storage holds outside the band.
            constexpr double K_POISON = 999.0;

            /// @brief Names a row after its layout, triangle, transpose and diagonal.
            std::string row_name(
                const ::testing::TestParamInfo<std::tuple<bool, bool, bool, bool>>& info)
            {
                return triangular_label(std::get<0>(info.param), std::get<1>(info.param),
                                        std::get<2>(info.param), std::get<3>(info.param));
            }
        } // namespace

        /** @brief Runs tbmv and tpmv on the host CPU queue, one flag set per row. */
        class Medium_SYCLTriangularProductWorkGroup
            : public HostDeviceTest,
              public ::testing::WithParamInterface<std::tuple<bool, bool, bool, bool>>
        {
            protected:
                /** @brief Returns an order that spans K_GROUPS work-groups of the queue and one more row. */
                [[nodiscard]] static int64_t order()
                {
                    const std::size_t group = Device::work_group_size(Device::profile_for(queue()));
                    return std::max<int64_t>(K_LEAST_ORDER,
                                             K_GROUPS * static_cast<int64_t>(group) + 1);
                }

                /** @brief Returns the layout of the row. */
                [[nodiscard]] Core::Layout layout() const
                {
                    return layout_of(std::get<0>(GetParam()));
                }

                /** @brief Returns whether the triangle of the row is the upper one. */
                [[nodiscard]] bool upper() const { return std::get<1>(GetParam()); }

                /** @brief Returns whether the row transposes A. */
                [[nodiscard]] bool transposed() const { return std::get<2>(GetParam()); }

                /** @brief Returns whether the diagonal of the row is the unit one. */
                [[nodiscard]] bool unit() const { return std::get<3>(GetParam()); }
        };

        /**
         * @brief Tests that tbmv over a band wider than a work-group, on an order that spans
         *        several work-groups and one more row, equals the dense product.
         *
         * Oracle: a dense product with the band a host loop cuts out of the triangle.
         * Size: medium, order 1031 or more, 70 off-diagonals.
         */
        TEST_P(Medium_SYCLTriangularProductWorkGroup, TbmvAcrossAWorkGroupBoundaryEqualsTheDenseProduct)
        {
            const int64_t n = order();
            const std::vector<double> a = small_integers<double>(static_cast<std::size_t>(n * n), 1);
            const std::vector<double> x = small_integers<double>(static_cast<std::size_t>(n), 2);
            const std::vector<double> band = band_of(triangle_of(a, n, upper(), unit()), n, n,
                                                     upper() ? 0 : K_BAND, upper() ? K_BAND : 0);
            const std::vector<double> expected =
                dense_matvec(band, n, n, transposed(), 1.0, x,
                             0.0, std::vector<double>(static_cast<std::size_t>(n), 0.0));
            const SharedArray<double> device_band(
                queue(), to_triangle_band(a, n, uplo_of(upper()), K_BAND, K_BAND + 1, layout(),
                                          K_POISON));
            SharedArray<double> device_x(queue(), x);
            SharedArray<double> work(queue(), static_cast<std::size_t>(n));

            Kernels::SYCL::tbmv(queue(), layout(), uplo_of(upper()), transpose_of(transposed()),
                                diag_of(unit()), n, K_BAND, device_band.get(), K_BAND + 1,
                                device_x.get(), 1, work.get(), {}).wait();

            EXPECT_EQ(device_x.values(), expected);
        }

        /**
         * @brief Tests that tpmv, on an order that spans several work-groups and one more row,
         *        equals the dense product.
         *
         * Oracle: a dense product with the triangle a host loop cuts out of the matrix.
         * Size: medium, order 1031 or more.
         */
        TEST_P(Medium_SYCLTriangularProductWorkGroup, TpmvAcrossAWorkGroupBoundaryEqualsTheDenseProduct)
        {
            const int64_t n = order();
            const std::vector<double> a = small_integers<double>(static_cast<std::size_t>(n * n), 1);
            const std::vector<double> x = small_integers<double>(static_cast<std::size_t>(n), 2);
            const std::vector<double> expected = dense_matvec(
                triangle_of(a, n, upper(), unit()), n, n, transposed(), 1.0, x, 0.0,
                std::vector<double>(static_cast<std::size_t>(n), 0.0));
            const SharedArray<double> device_packed(
                queue(), to_packed(a, n, uplo_of(upper()), layout()));
            SharedArray<double> device_x(queue(), x);
            SharedArray<double> work(queue(), static_cast<std::size_t>(n));

            Kernels::SYCL::tpmv(queue(), layout(), uplo_of(upper()), transpose_of(transposed()),
                                diag_of(unit()), n, device_packed.get(), device_x.get(), 1,
                                work.get(), {}).wait();

            EXPECT_EQ(device_x.values(), expected);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsTrianglesTransposesAndDiagonals,
                                 Medium_SYCLTriangularProductWorkGroup,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool(), ::testing::Bool()),
                                 row_name);
    } // namespace Test
} // namespace SushiBLAS
