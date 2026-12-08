/**************************************************************************/
/* test_gemv.cpp                                                          */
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
 * @file test_gemv.cpp
 * @brief Tests the SYCL gemv against the reference gemv on the host device.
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

#include <SushiBLAS/blas_kernels/reference/level2/gemv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/gemv.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Rows of the matrix; odd, so no launch shape divides it.
        constexpr int64_t K_ROWS = 37;

        /// @brief Columns of the matrix.
        constexpr int64_t K_COLUMNS = 53;

        /// @brief Names a row after its layout and its transpose.
        static std::string row_name(const ::testing::TestParamInfo<std::tuple<bool, bool>>& info)
        {
            return layout_transpose_label(std::get<0>(info.param), std::get<1>(info.param));
        }

        /// @brief Runs gemv on the host CPU queue, one layout and transpose at a time.
        class Medium_SYCLGemv : public HostDeviceTest,
                                public ::testing::WithParamInterface<std::tuple<bool, bool>>
        {
            protected:
                /**
                 * @brief Checks the SYCL gemv of element type T against the reference for the row.
                 * @details Every operand is a small integer, so both kernels compute without rounding.
                 */
                template<typename T>
                void expect_matches_the_reference()
                {
                    const Core::Layout layout = layout_of(std::get<0>(GetParam()));
                    const bool transposed = std::get<1>(GetParam());
                    const std::vector<T> a = small_integers<T>(K_ROWS * K_COLUMNS, 1);
                    const SharedArray<T> device_a(queue(), a);
                    const int64_t in_length = transposed ? K_ROWS : K_COLUMNS;
                    const int64_t out_length = transposed ? K_COLUMNS : K_ROWS;
                    const int64_t lda = (layout == Core::Layout::RowMajor) ? K_COLUMNS : K_ROWS;
                    const std::vector<T> x = small_integers<T>(2 * in_length, 2);
                    std::vector<T> y = small_integers<T>(out_length, 3);
                    const SharedArray<T> device_x(queue(), x);
                    SharedArray<T> device_y(queue(), y);

                    Kernels::SYCL::gemv(queue(), layout, transpose_of(transposed), K_ROWS,
                                        K_COLUMNS, T(3), device_a.get(), lda, device_x.get(), 2,
                                        T(-2), device_y.get(), 1, {}).wait();
                    Kernels::Reference::gemv(layout, transpose_of(transposed), K_ROWS, K_COLUMNS,
                                             T(3), a.data(), lda, x.data(), 2, T(-2), y.data(), 1);

                    EXPECT_EQ(device_y.values(), y);
                }
        };

        /// @brief Tests that the SYCL gemv of doubles matches the reference in one layout and transpose.
        TEST_P(Medium_SYCLGemv, MatchesTheReferenceInEveryLayoutAndTranspose)
        {
            expect_matches_the_reference<double>();
        }

        /// @brief Tests that the SYCL gemv of floats matches the reference in one layout and transpose.
        TEST_P(Medium_SYCLGemv, FloatMatchesTheReferenceInEveryLayoutAndTranspose)
        {
            expect_matches_the_reference<float>();
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsAndTransposes, Medium_SYCLGemv,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()), row_name);

        /// @brief Names a row after its layout, its transpose and its order.
        static std::string order_row_name(
            const ::testing::TestParamInfo<std::tuple<bool, bool, int64_t>>& info)
        {
            return std::string(layout_transpose_label(std::get<0>(info.param),
                                                      std::get<1>(info.param))) +
                   "Order" + std::to_string(static_cast<std::size_t>(std::get<2>(info.param)));
        }

        /// @brief Runs gemv on the host CPU queue over orders that leave partial row blocks.
        class Medium_SYCLGemvOrders
            : public HostDeviceTest,
              public ::testing::WithParamInterface<std::tuple<bool, bool, int64_t>>
        {

        };

        /// @brief Tests that gemv of an n x (n + 2) matrix matches the reference at every order.
        TEST_P(Medium_SYCLGemvOrders, MatchesTheReference)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool transposed = std::get<1>(GetParam());
            const int64_t m = std::get<2>(GetParam());
            const int64_t n = m + 2;
            const std::vector<double> a = small_integers<double>(m * n, 1);
            const SharedArray<double> device_a(queue(), a);
            const int64_t in_length = transposed ? m : n;
            const int64_t out_length = transposed ? n : m;
            const int64_t lda = (layout == Core::Layout::RowMajor) ? n : m;
            const std::vector<double> x = small_integers<double>(in_length, 2);
            std::vector<double> y = small_integers<double>(out_length, 3);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);

            Kernels::SYCL::gemv(queue(), layout, transpose_of(transposed), m, n, 2.0,
                                device_a.get(), lda, device_x.get(), 1, -1.0, device_y.get(), 1,
                                {}).wait();
            Kernels::Reference::gemv(layout, transpose_of(transposed), m, n, 2.0, a.data(), lda,
                                     x.data(), 1, -1.0, y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsTransposesAndOrders, Medium_SYCLGemvOrders,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Values(int64_t{1}, int64_t{31},
                                                                      int64_t{33}, int64_t{127},
                                                                      int64_t{129})),
                                 order_row_name);

        /// @brief Runs gemv_rows over rows [5, 19) on the host CPU queue, one layout and transpose at a time.
        class Medium_SYCLGemvRows : public HostDeviceTest,
                                    public ::testing::WithParamInterface<std::tuple<bool, bool>>
        {

        };

        /**
         * @brief Tests that gemv_rows over [5, 19) writes the reference's entries of y there and
         *        leaves every other entry as it was.
         */
        TEST_P(Medium_SYCLGemvRows, APartWritesExactlyItsRows)
        {
            const Core::Layout layout = layout_of(std::get<0>(GetParam()));
            const bool transposed = std::get<1>(GetParam());
            const int64_t first = 5;
            const int64_t last = 19;
            const std::vector<double> a = small_integers<double>(K_ROWS * K_COLUMNS, 1);
            const SharedArray<double> device_a(queue(), a);
            const int64_t in_length = transposed ? K_ROWS : K_COLUMNS;
            const int64_t out_length = transposed ? K_COLUMNS : K_ROWS;
            const int64_t lda = (layout == Core::Layout::RowMajor) ? K_COLUMNS : K_ROWS;
            const std::vector<double> x = small_integers<double>(2 * in_length, 2);
            const std::vector<double> before = small_integers<double>(out_length, 3);
            std::vector<double> whole = before;
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), before);

            Kernels::SYCL::gemv_rows(queue(), layout, transpose_of(transposed), K_ROWS, K_COLUMNS,
                                     3.0, device_a.get(), lda, device_x.get(), 2, -2.0,
                                     device_y.get(), 1, Kernels::SYCL::RowRange{first, last - first},
                                     {}).wait();
            Kernels::Reference::gemv(layout, transpose_of(transposed), K_ROWS, K_COLUMNS, 3.0,
                                     a.data(), lda, x.data(), 2, -2.0, whole.data(), 1);

            const std::vector<double> part = device_y.values();
            for (std::size_t row = 0; row < part.size(); ++row)
            {
                const bool inside = static_cast<int64_t>(row) >= first && static_cast<int64_t>(row) < last;
                EXPECT_EQ(part[row], inside ? whole[row] : before[row]) << "row " << row;
            }
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsAndTransposes, Medium_SYCLGemvRows,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()), row_name);
    } // namespace Test
} // namespace SushiBLAS
