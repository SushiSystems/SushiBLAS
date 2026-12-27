/**************************************************************************/
/* test_ger.cpp                                                           */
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
 * @file test_ger.cpp
 * @brief Tests the SYCL ger against the reference ger on the host device.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/ger.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/ger.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Names a row after its layout.
        static std::string layout_name(const ::testing::TestParamInfo<bool>& info)
        {
            return info.param ? "RowMajor" : "ColumnMajor";
        }

        /// @brief Runs ger on the host CPU queue, one layout at a time.
        class Medium_SYCLGer : public HostDeviceTest, public ::testing::WithParamInterface<bool>
        {

        };

        /// @brief Tests that the SYCL ger matches the reference in one layout.
        TEST_P(Medium_SYCLGer, MatchesTheReferenceInEitherLayout)
        {
            const Core::Layout layout = layout_of(GetParam());
            const int64_t m = 33;
            const int64_t n = 47;
            const std::vector<float> x = small_integers<float>(m, 2);
            const std::vector<float> y = small_integers<float>(2 * n, 3);
            const SharedArray<float> device_x(queue(), x);
            const SharedArray<float> device_y(queue(), y);
            const int64_t lda = (layout == Core::Layout::RowMajor) ? n : m;
            std::vector<float> a = small_integers<float>(m * n, 1);
            SharedArray<float> device_a(queue(), a);

            Kernels::SYCL::ger(queue(), layout, m, n, 3.0f, device_x.get(), 1, device_y.get(), 2,
                               device_a.get(), lda, {}).wait();
            Kernels::Reference::ger(layout, m, n, 3.0f, x.data(), 1, y.data(), 2, a.data(), lda);

            EXPECT_EQ(device_a.values(), a);
        }

        INSTANTIATE_TEST_SUITE_P(Layouts, Medium_SYCLGer, ::testing::Bool(), layout_name);

        /// @brief Runs ger_rows over rows [5, 19) on the host CPU queue, one layout at a time.
        class Medium_SYCLGerRows : public HostDeviceTest, public ::testing::WithParamInterface<bool>
        {

        };

        /**
         * @brief Tests that ger_rows over [5, 19) writes the reference's elements of A in those
         *        rows and leaves every other element as it was.
         */
        TEST_P(Medium_SYCLGerRows, APartWritesExactlyItsRows)
        {
            const Core::Layout layout = layout_of(GetParam());
            const int64_t m = 33;
            const int64_t n = 47;
            const int64_t first = 5;
            const int64_t last = 19;
            const std::vector<float> x = small_integers<float>(m, 2);
            const std::vector<float> y = small_integers<float>(2 * n, 3);
            const SharedArray<float> device_x(queue(), x);
            const SharedArray<float> device_y(queue(), y);
            const int64_t lda = (layout == Core::Layout::RowMajor) ? n : m;
            const std::vector<float> before = small_integers<float>(m * n, 1);
            std::vector<float> whole = before;
            SharedArray<float> device_a(queue(), before);

            Kernels::SYCL::ger_rows(queue(), layout, m, n, 3.0f, device_x.get(), 1, device_y.get(),
                                    2, device_a.get(), lda,
                                    Kernels::SYCL::RowRange{first, last - first}, {}).wait();
            Kernels::Reference::ger(layout, m, n, 3.0f, x.data(), 1, y.data(), 2, whole.data(),
                                    lda);

            const std::vector<float> part = device_a.values();
            for (int64_t i = 0; i < m; ++i)
                for (int64_t j = 0; j < n; ++j)
                {
                    const std::size_t at = static_cast<std::size_t>(
                        layout == Core::Layout::RowMajor ? i * lda + j : j * lda + i);
                    const bool inside = i >= first && i < last;
                    EXPECT_EQ(part[at], inside ? whole[at] : before[at]) << "(" << i << ", " << j << ")";
                }
        }

        INSTANTIATE_TEST_SUITE_P(Layouts, Medium_SYCLGerRows, ::testing::Bool(), layout_name);

        /// @brief Tests that a matrix of more rows than a CUDA grid takes groups on one axis is updated whole.
        TEST(Large_SYCLGer, AMatrixOfSeventyThousandRowsMatchesTheReference)
        {
            sycl::queue& queue = TestEnvironment::queue();
            const int64_t m = 70000;
            const int64_t n = 1024;
            const std::vector<float> x = small_integers<float>(m, 2);
            const std::vector<float> y = small_integers<float>(n, 3);
            const SharedArray<float> device_x(queue, x);
            const SharedArray<float> device_y(queue, y);
            std::vector<float> a = small_integers<float>(m * n, 1);
            SharedArray<float> device_a(queue, a);

            Kernels::SYCL::ger(queue, Core::Layout::RowMajor, m, n, 3.0f, device_x.get(), 1,
                               device_y.get(), 1, device_a.get(), n, {}).wait();
            Kernels::Reference::ger(Core::Layout::RowMajor, m, n, 3.0f, x.data(), 1, y.data(), 1,
                                    a.data(), n);

            EXPECT_TRUE(device_a.values() == a);
        }
    } // namespace Test
} // namespace SushiBLAS
