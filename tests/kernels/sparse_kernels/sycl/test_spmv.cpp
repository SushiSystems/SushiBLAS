/**************************************************************************/
/* test_spmv.cpp                                                          */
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
 * @file test_spmv.cpp
 * @brief Tests the SYCL spmv, plain and scattered transposed, against the reference spmv.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <string>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/sparse_fixtures/integer_csr.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_product.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/reference/spmv.hpp>
#include <SushiBLAS/sparse_kernels/sycl/row_blocks.hpp>
#include <SushiBLAS/sparse_kernels/sycl/spmv.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief One form of the spmv. */
            struct FormRow
            {
                    const char* name;    /**< The row suffix. */
                    bool transposed;     /**< Whether op(A) is the transpose. */
                    std::size_t blocks;  /**< The row blocks of the scatter; 0 takes the count of the profile. */
            };

            /** @brief Returns the plain form, the transposed form, and the transposed form at each block count. */
            std::vector<FormRow> form_rows()
            {
                return {{"Plain", false, 0},
                        {"Transposed", true, 0},
                        {"TransposedWithOneBlock", true, 1},
                        {"TransposedWithTwoBlocks", true, 2},
                        {"TransposedWithThreeBlocks", true, 3},
                        {"TransposedWithSevenBlocks", true, 7},
                        {"TransposedWithSixtyFourBlocks", true, 64},
                        {"TransposedWithTheMaximumOfBlocks", true,
                         Kernels::SYCL::K_MAX_SCATTER_BLOCKS}};
            }

            /** @brief Returns the block count a row asks for, or the one of the profile when it asks for none. */
            std::size_t blocks_of(const FormRow& row, const Device::Profile& profile,
                                  int64_t outputs, int64_t nnz)
            {
                return row.blocks != 0 ? row.blocks
                                       : Kernels::SYCL::scatter_blocks(profile, outputs, nnz);
            }

            /// @brief Names a row, which gtest takes as the test's suffix.
            std::string form_row_name(const ::testing::TestParamInfo<FormRow>& info)
            {
                return info.param.name;
            }
        } // namespace

        /** @brief Runs spmv on the host CPU queue, one form at a time. */
        class Medium_SYCLSparseSpmv : public HostDeviceTest, public ::testing::WithParamInterface<FormRow>
        {

        };

        TEST_P(Medium_SYCLSparseSpmv, MatchesTheReferencePlainAndTransposed)
        {
            const bool transposed = GetParam().transposed;
            // Every value is a small integer, so both kernels compute without rounding.
            const int64_t rows = 311;
            const int64_t cols = 257;
            const IntegerCsr a = integer_csr(rows, cols, 1, false);
            const SharedArray<int64_t> offsets(queue(), a.offsets);
            const SharedArray<int64_t> columns(queue(), a.columns);
            const SharedArray<double> values(queue(), a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{rows, cols, a.nnz(), 0,
                                                              offsets.get(), columns.get()};
            const Kernels::CsrPattern<int64_t> host_pattern{rows, cols, a.nnz(), 0,
                                                            a.offsets.data(), a.columns.data()};
            const int64_t outputs = transposed ? cols : rows;
            const std::size_t blocks =
                blocks_of(GetParam(), Device::profile_for(queue()), outputs, a.nnz());
            SharedArray<Kernels::Accumulator<double>> partials(
                queue(), blocks * static_cast<std::size_t>(outputs));
            const std::vector<double> x = small_integers<double>(transposed ? rows : cols, 2);
            std::vector<double> y = small_integers<double>(outputs, 3);
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), y);

            Kernels::SYCL::spmv(queue(), transpose_of(transposed), device_pattern, values.get(),
                                2.0, device_x.get(), 1, -1.0, device_y.get(), 1, partials.get(),
                                blocks, {}).wait();
            Kernels::Reference::spmv(transpose_of(transposed), host_pattern, a.values.data(), 2.0,
                                     x.data(), 1, -1.0, y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        namespace
        {
            /** @brief Holds the rows of the one-column matrix whose sum depends on its order. */
            constexpr int64_t K_COLUMN_ROWS = 64;

            /** @brief Holds a one-column CSR matrix and the sum of its column by ascending row. */
            struct OrderSensitiveColumn
            {
                    std::vector<int64_t> offsets; /**< One entry a row. */
                    std::vector<double> values;   /**< 1e16, 1 and -1e16 in turn. */
                    double ascending_sum = 0.0;   /**< The values added from row 0 down. */
            };

            /** @brief Returns the column whose rounded sum changes when its rows reorder. */
            OrderSensitiveColumn order_sensitive_column()
            {
                OrderSensitiveColumn column;
                column.offsets.resize(K_COLUMN_ROWS + 1);
                column.values.resize(K_COLUMN_ROWS);
                for (std::size_t r = 0; r < static_cast<std::size_t>(K_COLUMN_ROWS); ++r)
                {
                    column.offsets[r + 1] = static_cast<int64_t>(r) + 1;
                    column.values[r] = r % 3 == 0 ? 1.0e16 : (r % 3 == 1 ? 1.0 : -1.0e16);
                    column.ascending_sum += column.values[r];
                }
                return column;
            }

            /** @brief Returns y = 2 A^T x - y over a column view, for an integer A of a seed. */
            std::vector<double> column_view_product(sycl::queue& queue, int64_t rows,
                                                    int64_t cols, const IntegerCsr& a)
            {
                const SharedArray<int64_t> offsets(queue, a.offsets);
                const SharedArray<int64_t> columns(queue, a.columns);
                const SharedArray<double> values(queue, a.values);
                const Kernels::CsrPattern<int64_t> pattern{rows, cols, a.nnz(), 0, offsets.get(),
                                                           columns.get()};
                const Kernels::SYCL::CscViewLayout layout =
                    Kernels::SYCL::csc_view_layout<double>(rows, cols, a.nnz());
                SharedArray<unsigned char> scratch(queue, layout.bytes);
                const SharedArray<double> x(queue, small_integers<double>(rows, 2));
                SharedArray<double> y(queue, small_integers<double>(cols, 3));
                Kernels::SYCL::spmv_by_columns(queue, Core::Transpose::Trans, pattern,
                                               values.get(), 2.0, x.get(), 1, -1.0, y.get(), 1,
                                               scratch.get(), layout, {})
                    .wait();
                return y.values();
            }

            /** @brief Returns y = 2 A^T x - y by the reference, for the same operands. */
            std::vector<double> reference_transposed(int64_t rows, int64_t cols,
                                                     const IntegerCsr& a)
            {
                const Kernels::CsrPattern<int64_t> pattern{rows, cols, a.nnz(), 0,
                                                           a.offsets.data(), a.columns.data()};
                const std::vector<double> x = small_integers<double>(rows, 2);
                std::vector<double> y = small_integers<double>(cols, 3);
                Kernels::Reference::spmv(Core::Transpose::Trans, pattern, a.values.data(), 2.0,
                                         x.data(), 1, -1.0, y.data(), 1);
                return y;
            }
        } // namespace

        /** @brief Runs the transposed spmv over a column view on the host CPU queue. */
        class Medium_SYCLSparseSpmvByColumns : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLSparseSpmvByColumns, MatchesTheReferenceWhereColumnsSortByInsertion)
        {
            const IntegerCsr a = integer_csr(40, 300, 4, false);

            EXPECT_EQ(column_view_product(queue(), 40, 300, a), reference_transposed(40, 300, a));
        }

        TEST_F(Medium_SYCLSparseSpmvByColumns, MatchesTheReferenceWhereColumnsSortByHeap)
        {
            const IntegerCsr a = integer_csr(311, 257, 5, false);

            EXPECT_EQ(column_view_product(queue(), 311, 257, a), reference_transposed(311, 257, a));
        }

        TEST_F(Medium_SYCLSparseSpmvByColumns, AddsAColumnByAscendingRow)
        {
            const OrderSensitiveColumn column = order_sensitive_column();
            const SharedArray<int64_t> offsets(queue(), column.offsets);
            const SharedArray<int64_t> columns(queue(), std::vector<int64_t>(K_COLUMN_ROWS, 0));
            const SharedArray<double> values(queue(), column.values);
            const Kernels::CsrPattern<int64_t> pattern{K_COLUMN_ROWS, 1, K_COLUMN_ROWS, 0,
                                                       offsets.get(), columns.get()};
            const Kernels::SYCL::CscViewLayout layout =
                Kernels::SYCL::csc_view_layout<double>(K_COLUMN_ROWS, 1, K_COLUMN_ROWS);
            SharedArray<unsigned char> scratch(queue(), layout.bytes);
            const SharedArray<double> x(queue(), std::vector<double>(K_COLUMN_ROWS, 1.0));
            SharedArray<double> y(queue(), std::vector<double>(1, 0.0));

            Kernels::SYCL::spmv_by_columns(queue(), Core::Transpose::Trans, pattern, values.get(),
                                           1.0, x.get(), 1, 0.0, y.get(), 1, scratch.get(),
                                           layout, {})
                .wait();

            EXPECT_EQ(y.values()[0], column.ascending_sum);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLSparseSpmv, ::testing::ValuesIn(form_rows()),
                                 form_row_name);

        /** @brief Runs csr_spmv_rows on the host CPU queue. */
        class Medium_SYCLSparseSpmvRows : public HostDeviceTest
        {

        };

        /**
         * @brief Tests that csr_spmv_rows over [37, 210) writes the reference's entries of a strided y
         *        there and leaves every other entry as it was.
         */
        TEST_F(Medium_SYCLSparseSpmvRows, APartWritesExactlyItsRows)
        {
            const int64_t rows = 311;
            const int64_t cols = 257;
            const int64_t first = 37;
            const int64_t last = 210;
            const IntegerCsr a = integer_csr(rows, cols, 1, false);
            const SharedArray<int64_t> offsets(queue(), a.offsets);
            const SharedArray<int64_t> columns(queue(), a.columns);
            const SharedArray<double> values(queue(), a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{rows, cols, a.nnz(), 0,
                                                              offsets.get(), columns.get()};
            const Kernels::CsrPattern<int64_t> host_pattern{rows, cols, a.nnz(), 0,
                                                            a.offsets.data(), a.columns.data()};
            const std::vector<double> x = small_integers<double>(cols, 2);
            const std::vector<double> before = small_integers<double>(2 * rows, 3);
            std::vector<double> whole = before;
            const SharedArray<double> device_x(queue(), x);
            SharedArray<double> device_y(queue(), before);

            Kernels::SYCL::csr_spmv_rows(queue(), device_pattern, values.get(), 2.0, device_x.get(), 1,
                                     -1.0, device_y.get(), 2,
                                     Kernels::SYCL::RowRange{first, last - first}, {}).wait();
            Kernels::Reference::spmv(Core::Transpose::NoTrans, host_pattern, a.values.data(), 2.0,
                                     x.data(), 1, -1.0, whole.data(), 2);

            const std::vector<double> part = device_y.values();
            for (std::size_t element = 0; element < part.size(); ++element)
            {
                const int64_t row = static_cast<int64_t>(element) / 2;
                const bool inside = element % 2 == 0 && row >= first && row < last;
                EXPECT_EQ(part[element], inside ? whole[element] : before[element]) << "element " << element;
            }
        }

        namespace
        {
            /** @brief One CSR matrix whose row i holds i % (longest + 1) entries. */
            struct RowLengthRow
            {
                const char* name; /**< The row suffix. */
                int64_t longest;  /**< Entries of the longest row. */
            };

            /** @brief Returns matrices whose mean row lengths take 1, 4, 16 and 32 of 32 lanes. */
            std::vector<RowLengthRow> row_length_rows()
            {
                return {{"MeanOfOne", 2}, {"MeanOfThree", 6}, {"MeanOfTwelve", 24},
                        {"MeanOfForty", 80}};
            }

            /// @brief Names a row, which gtest takes as the test's suffix.
            std::string row_length_name(const ::testing::TestParamInfo<RowLengthRow>& info)
            {
                return info.param.name;
            }

            /** @brief Returns an integer CSR matrix whose row i holds i % (longest + 1) entries. */
            IntegerCsr rows_up_to(int64_t rows, int64_t cols, int64_t longest)
            {
                const int64_t step = cols / (longest + 1);
                IntegerCsr m;
                m.rows = rows;
                m.cols = cols;
                m.offsets.push_back(0);
                for (int64_t i = 0; i < rows; ++i)
                {
                    for (int64_t e = 0; e < i % (longest + 1); ++e)
                    {
                        m.columns.push_back(e * step + i % step);
                        m.values.push_back(static_cast<double>((i + e) % 7 - 3));
                    }
                    m.offsets.push_back(static_cast<int64_t>(m.columns.size()));
                }
                return m;
            }
        } // namespace

        /** @brief Runs csr_spmv_rows on the test device, one mean row length at a time. */
        class Large_SYCLSparseSpmvRowLengths : public ::testing::TestWithParam<RowLengthRow>
        {

        };

        TEST_P(Large_SYCLSparseSpmvRowLengths, EveryRowMatchesTheReference)
        {
            // Every value is a small integer, so each row sums without rounding in any order.
            sycl::queue& queue = TestEnvironment::queue();
            const int64_t rows = 4099;
            const int64_t cols = 1031;
            const IntegerCsr a = rows_up_to(rows, cols, GetParam().longest);
            const SharedArray<int64_t> offsets(queue, a.offsets);
            const SharedArray<int64_t> columns(queue, a.columns);
            const SharedArray<double> values(queue, a.values);
            const Kernels::CsrPattern<int64_t> device_pattern{rows, cols, a.nnz(), 0,
                                                              offsets.get(), columns.get()};
            const Kernels::CsrPattern<int64_t> host_pattern{rows, cols, a.nnz(), 0,
                                                            a.offsets.data(), a.columns.data()};
            const std::vector<double> x = small_integers<double>(cols, 2);
            std::vector<double> y = small_integers<double>(rows, 3);
            const SharedArray<double> device_x(queue, x);
            SharedArray<double> device_y(queue, y);

            Kernels::SYCL::csr_spmv_rows(queue, device_pattern, values.get(), 2.0, device_x.get(),
                                         1, -1.0, device_y.get(), 1,
                                         Kernels::SYCL::RowRange{0, rows}, {}).wait();
            Kernels::Reference::spmv(Core::Transpose::NoTrans, host_pattern, a.values.data(), 2.0,
                                     x.data(), 1, -1.0, y.data(), 1);

            EXPECT_EQ(device_y.values(), y);
        }

        INSTANTIATE_TEST_SUITE_P(, Large_SYCLSparseSpmvRowLengths,
                                 ::testing::ValuesIn(row_length_rows()), row_length_name);
    } // namespace Test
} // namespace SushiBLAS
