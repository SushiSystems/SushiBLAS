/**************************************************************************/
/* test_spmm.cpp                                                          */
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
 * @file test_spmm.cpp
 * @brief Tests the SYCL spmm against the reference spmm and, transposed, against a dense product and a hand-rounded float sum.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <string>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/sparse_fixtures/integer_csr.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/reference/spmm.hpp>
#include <SushiBLAS/sparse_kernels/sycl/row_blocks.hpp>
#include <SushiBLAS/sparse_kernels/sycl/spmm.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief One layout and one form of the spmm. */
            struct SpmmRow
            {
                    const char* name;    /**< The row's suffix. */
                    Core::Layout layout; /**< The layout of B and C. */
                    bool transposed;     /**< Whether op(A) is the transpose. */
            };

            /** @brief Returns the four combinations of layout and form. */
            std::vector<SpmmRow> spmm_rows()
            {
                return {{"RowMajorPlain", Core::Layout::RowMajor, false},
                        {"RowMajorTransposed", Core::Layout::RowMajor, true},
                        {"ColumnMajorPlain", Core::Layout::ColumnMajor, false},
                        {"ColumnMajorTransposed", Core::Layout::ColumnMajor, true}};
            }

            /// @brief Names a row, which gtest takes as the test's suffix.
            std::string spmm_row_name(const ::testing::TestParamInfo<SpmmRow>& info)
            {
                return info.param.name;
            }

            /** @brief Holds the alpha of the transposed tests, other than one. */
            constexpr double K_ALPHA = 3.0;

            /** @brief Holds the beta of the transposed tests, other than zero. */
            constexpr double K_BETA = 2.0;

            /** @brief One layout and one row-block count of the transposed spmm. */
            struct TransposedRow
            {
                    const char* name;    /**< The row's suffix. */
                    Core::Layout layout; /**< The layout of B and C. */
                    std::size_t blocks;  /**< The row blocks of the scatter; 0 takes the count of the profile. */
            };

            /** @brief Returns the row-major rows at each block count and the column-major rows at three. */
            std::vector<TransposedRow> transposed_rows()
            {
                return {{"RowMajorProfileBlocks", Core::Layout::RowMajor, 0},
                        {"RowMajorOneBlock", Core::Layout::RowMajor, 1},
                        {"RowMajorTwoBlocks", Core::Layout::RowMajor, 2},
                        {"RowMajorThreeBlocks", Core::Layout::RowMajor, 3},
                        {"RowMajorSevenBlocks", Core::Layout::RowMajor, 7},
                        {"RowMajorSixtyFourBlocks", Core::Layout::RowMajor, 64},
                        {"ColumnMajorProfileBlocks", Core::Layout::ColumnMajor, 0},
                        {"ColumnMajorThreeBlocks", Core::Layout::ColumnMajor, 3}};
            }

            /// @brief Names a row, which gtest takes as the test's suffix.
            std::string transposed_row_name(const ::testing::TestParamInfo<TransposedRow>& info)
            {
                return info.param.name;
            }

            /** @brief Returns column j of a row-major dense matrix of rows rows and nrhs columns. */
            std::vector<double> column_of(const std::vector<double>& dense, int64_t rows,
                                          int64_t nrhs, int64_t j)
            {
                std::vector<double> out(static_cast<std::size_t>(rows));
                for (int64_t i = 0; i < rows; ++i)
                    out[static_cast<std::size_t>(i)] = element(dense, nrhs, i, j);
                return out;
            }

            /** @brief Returns K_ALPHA A^T B + K_BETA C, row-major, one column at a time with the dense oracle. */
            std::vector<double> dense_transposed_product(const IntegerCsr& a,
                                                         const std::vector<double>& b,
                                                         const std::vector<double>& c,
                                                         int64_t nrhs)
            {
                std::vector<double> expected(static_cast<std::size_t>(a.cols * nrhs));
                for (int64_t j = 0; j < nrhs; ++j)
                {
                    const std::vector<double> product = dense_matvec(
                        a.dense(), a.rows, a.cols, true, K_ALPHA, column_of(b, a.rows, nrhs, j),
                        K_BETA, column_of(c, a.cols, nrhs, j));
                    for (int64_t i = 0; i < a.cols; ++i)
                        expected[static_cast<std::size_t>(i * nrhs + j)] =
                            product[static_cast<std::size_t>(i)];
                }
                return expected;
            }
        } // namespace

        /** @brief Runs spmm on the host CPU queue, one layout and form at a time. */
        class Medium_SYCLSpmm : public HostDeviceTest, public ::testing::WithParamInterface<SpmmRow>
        {

        };

        TEST_P(Medium_SYCLSpmm, MatchesTheReferenceForEveryLayoutAndForm)
        {
            const SpmmRow& row = GetParam();
            const int64_t rows = 97;
            const int64_t cols = 83;
            const int64_t nrhs = 5;
            const IntegerCsr a = integer_csr(rows, cols, 2, false);
            const SharedArray<int64_t> offsets(queue(), a.offsets);
            const SharedArray<int64_t> columns(queue(), a.columns);
            const SharedArray<double> values(queue(), a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{rows, cols, a.nnz(), 0,
                                                              offsets.get(), columns.get()};
            const Kernels::CsrPattern<int64_t> host_pattern{rows, cols, a.nnz(), 0,
                                                            a.offsets.data(), a.columns.data()};
            const int64_t in_rows = row.transposed ? rows : cols;
            const int64_t out_rows = row.transposed ? cols : rows;
            const bool row_major = (row.layout == Core::Layout::RowMajor);
            const std::vector<double> b = small_integers<double>(in_rows * nrhs, 3);
            std::vector<double> c = small_integers<double>(out_rows * nrhs, 4);
            const SharedArray<double> device_b(queue(), b);
            SharedArray<double> device_c(queue(), c);
            const std::size_t blocks =
                row.transposed ? Kernels::SYCL::scatter_blocks(Device::profile_for(queue()),
                                                               cols * nrhs, a.nnz())
                               : std::size_t{0};
            SharedArray<Kernels::Accumulator<double>> partials(
                queue(), blocks * static_cast<std::size_t>(cols * nrhs));

            Kernels::SYCL::spmm(queue(), row.layout, transpose_of(row.transposed), device_pattern,
                                values.get(), nrhs, 2.0, device_b.get(),
                                row_major ? nrhs : in_rows, 1.0, device_c.get(),
                                row_major ? nrhs : out_rows, partials.get(), blocks, {}).wait();
            Kernels::Reference::spmm(row.layout, transpose_of(row.transposed), host_pattern,
                                     a.values.data(), nrhs, 2.0, b.data(),
                                     row_major ? nrhs : in_rows, 1.0, c.data(),
                                     row_major ? nrhs : out_rows);

            EXPECT_EQ(device_c.values(), c);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLSpmm, ::testing::ValuesIn(spmm_rows()),
                                 spmm_row_name);

        /**
         * @brief Runs the transposed spmm in one layout at one row-block count, against the dense
         *        product, with alpha other than one and beta other than zero.
         */
        class Medium_SYCLSpmmTransposed : public HostDeviceTest,
                                          public ::testing::WithParamInterface<TransposedRow>
        {

        };

        TEST_P(Medium_SYCLSpmmTransposed, ScalesTheFoldedSumByAlphaAndBetaOnceForEveryColumn)
        {
            const TransposedRow& row = GetParam();
            const int64_t rows = 97;
            const int64_t cols = 83;
            const int64_t nrhs = 6;
            const IntegerCsr a = integer_csr(rows, cols, 2, false);
            const SharedArray<int64_t> offsets(queue(), a.offsets);
            const SharedArray<int64_t> columns(queue(), a.columns);
            const SharedArray<double> values(queue(), a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{rows, cols, a.nnz(), 0,
                                                              offsets.get(), columns.get()};
            const std::vector<double> b = small_integers<double>(rows * nrhs, 3);
            const std::vector<double> c = small_integers<double>(cols * nrhs, 4);
            const bool row_major = (row.layout == Core::Layout::RowMajor);
            const std::vector<double> stored_b = in_layout(b, rows, nrhs, row.layout);
            const std::size_t blocks =
                row.blocks != 0
                    ? row.blocks
                    : Kernels::SYCL::scatter_blocks(Device::profile_for(queue()), cols * nrhs,
                                                    a.nnz());
            SharedArray<Kernels::Accumulator<double>> partials(
                queue(), blocks * static_cast<std::size_t>(cols * nrhs));
            const SharedArray<double> device_b(queue(), stored_b);
            SharedArray<double> device_c(queue(), in_layout(c, cols, nrhs, row.layout));

            Kernels::SYCL::spmm(queue(), row.layout, Core::Transpose::Trans, device_pattern,
                                values.get(), nrhs, K_ALPHA, device_b.get(),
                                row_major ? nrhs : rows, K_BETA, device_c.get(),
                                row_major ? nrhs : cols, partials.get(), blocks, {}).wait();

            EXPECT_EQ(device_c.values(),
                      in_layout(dense_transposed_product(a, b, c, nrhs), cols, nrhs, row.layout));
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLSpmmTransposed,
                                 ::testing::ValuesIn(transposed_rows()), transposed_row_name);

        /** @brief Runs the transposed spmm on one float column at one block. */
        class Medium_SYCLSpmmTransposedAlpha : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLSpmmTransposedAlpha, AppliesAlphaToTheSumAndNotToEveryTerm)
        {
            // Three entries of 1 in one column, against b = {1, 2^-24, 2^-24}, with alpha = 3.
            const std::vector<int64_t> offsets = {0, 1, 2, 3};
            const std::vector<int64_t> columns = {0, 0, 0};
            const std::vector<float> a = {1.0f, 1.0f, 1.0f};
            const std::vector<float> b = {1.0f, 0x1p-24f, 0x1p-24f};
            const SharedArray<int64_t> device_offsets(queue(), offsets);
            const SharedArray<int64_t> device_columns(queue(), columns);
            const SharedArray<float> values(queue(), a);
            const SharedArray<float> device_b(queue(), b);
            SharedArray<float> device_c(queue(), std::vector<float>{0.0f});
            SharedArray<Kernels::Accumulator<float>> partials(queue(), std::size_t{1});
            const Kernels::CsrPattern<int64_t> pattern{3, 1, 3, 0, device_offsets.get(),
                                                       device_columns.get()};

            Kernels::SYCL::spmm(queue(), Core::Layout::RowMajor, Core::Transpose::Trans, pattern,
                                values.get(), 1, 3.0f, device_b.get(), 1, 0.0f, device_c.get(), 1,
                                partials.get(), 1, {}).wait();

            EXPECT_EQ(device_c.values(), std::vector<float>{3.0f});
        }

        /// @brief Runs csr_spmm_rows over rows [11, 40) on the host CPU queue, one layout at a time.
        class Medium_SYCLSpmmRows : public HostDeviceTest,
                                    public ::testing::WithParamInterface<Core::Layout>
        {

        };

        /**
         * @brief Tests that csr_spmm_rows over [11, 40) writes the reference's rows of C there and
         *        leaves every other row as it was.
         */
        TEST_P(Medium_SYCLSpmmRows, APartWritesExactlyItsRows)
        {
            const Core::Layout layout = GetParam();
            const bool row_major = (layout == Core::Layout::RowMajor);
            const int64_t rows = 97;
            const int64_t cols = 83;
            const int64_t nrhs = 3;
            const int64_t first = 11;
            const int64_t last = 40;
            const IntegerCsr a = integer_csr(rows, cols, 2, false);
            const SharedArray<int64_t> offsets(queue(), a.offsets);
            const SharedArray<int64_t> columns(queue(), a.columns);
            const SharedArray<double> values(queue(), a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{rows, cols, a.nnz(), 0,
                                                              offsets.get(), columns.get()};
            const Kernels::CsrPattern<int64_t> host_pattern{rows, cols, a.nnz(), 0,
                                                            a.offsets.data(), a.columns.data()};
            const std::vector<double> b = small_integers<double>(cols * nrhs, 3);
            const std::vector<double> before = small_integers<double>(rows * nrhs, 4);
            std::vector<double> whole = before;
            const SharedArray<double> device_b(queue(), b);
            SharedArray<double> device_c(queue(), before);

            Kernels::SYCL::csr_spmm_rows(queue(), layout, device_pattern, values.get(), nrhs, 2.0,
                                     device_b.get(), row_major ? nrhs : cols, -1.0, device_c.get(),
                                     row_major ? nrhs : rows,
                                     Kernels::SYCL::RowRange{first, last - first}, {}).wait();
            Kernels::Reference::spmm(layout, Core::Transpose::NoTrans, host_pattern,
                                     a.values.data(), nrhs, 2.0, b.data(), row_major ? nrhs : cols,
                                     -1.0, whole.data(), row_major ? nrhs : rows);

            const std::vector<double> part = device_c.values();
            for (std::size_t element = 0; element < part.size(); ++element)
            {
                const int64_t row = row_major ? static_cast<int64_t>(element) / nrhs
                                              : static_cast<int64_t>(element) % rows;
                const bool inside = row >= first && row < last;
                EXPECT_EQ(part[element], inside ? whole[element] : before[element]) << "element " << element;
            }
        }

        INSTANTIATE_TEST_SUITE_P(BothLayouts, Medium_SYCLSpmmRows,
                                 ::testing::Values(Core::Layout::RowMajor, Core::Layout::ColumnMajor));
    } // namespace Test
} // namespace SushiBLAS
