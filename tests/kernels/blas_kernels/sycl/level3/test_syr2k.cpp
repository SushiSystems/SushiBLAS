/**************************************************************************/
/* test_syr2k.cpp                                                         */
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
 * @file test_syr2k.cpp
 * @brief Tests the SYCL syr2k against the reference syr2k on the host device, batched included.
 * @author Mustafa Garip
 */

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

#include <SushiBLAS/blas_kernels/reference/level3/syr2k.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/syr2k.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The order of C; odd, so no tile divides it.
        constexpr int64_t K_ORDER = 53;

        /// @brief The inner dimension of the update.
        constexpr int64_t K_DEPTH = 29;

        /// @brief The matrices of the batch.
        constexpr int64_t K_BATCH = 2;

        /// @brief Names a row after its layout, triangle and transpose.
        static std::string row_name(const ::testing::TestParamInfo<std::tuple<bool, bool, bool>>& info)
        {
            return layout_uplo_label(std::get<0>(info.param), std::get<1>(info.param)) +
                   (std::get<2>(info.param) ? "Trans" : "NoTrans");
        }

        /// @brief Runs syr2k on the host CPU queue, one layout, triangle and transpose at a time.
        class Medium_SYCLSyr2k : public HostDeviceTest, public ::testing::WithParamInterface<std::tuple<bool, bool, bool>>
        {

        };

        /// @brief Tests that the SYCL syr2k matches the reference for one layout, triangle and transpose.
        TEST_P(Medium_SYCLSyr2k, MatchesTheReference)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool upper = std::get<1>(GetParam());
            const bool transposed = std::get<2>(GetParam());
            const int64_t panel = K_ORDER * K_DEPTH;
            const std::vector<double> a = small_integers<double>(K_BATCH * panel, 1);
            const std::vector<double> b = small_integers<double>(K_BATCH * panel, 2);
            const SharedArray<double> device_a(queue(), a);
            const SharedArray<double> device_b(queue(), b);
            const bool by_rows = (layout == Core::Layout::RowMajor) != transposed;
            const int64_t ld = by_rows ? K_DEPTH : K_ORDER;
            const int64_t square = K_ORDER * K_ORDER;
            std::vector<double> c = small_integers<double>(K_BATCH * square, 3);
            SharedArray<double> device_c(queue(), c);

            Kernels::SYCL::syr2k(queue(), layout, uplo_of(upper),
                                 transpose_of(transposed), K_ORDER, K_DEPTH, 3.0,
                                 device_a.get(), ld, panel, device_b.get(), ld,
                                 panel, 2.0, device_c.get(), K_ORDER, square,
                                 K_BATCH, {}).wait();
            Kernels::Reference::syr2k(layout, uplo_of(upper), transpose_of(transposed),
                                      K_ORDER, K_DEPTH, 3.0, a.data(), ld, panel,
                                      b.data(), ld, panel, 2.0, c.data(), K_ORDER,
                                      square, K_BATCH);

            EXPECT_EQ(device_c.values(), c);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsTrianglesAndTransposes, Medium_SYCLSyr2k,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool()),
                                 row_name);
    } // namespace Test
} // namespace SushiBLAS
