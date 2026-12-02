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
 * @brief Tests the SYCL spmm against the reference spmm in both layouts and both forms.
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
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/sparse_fixtures/integer_csr.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/reference/spmm.hpp>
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
            SharedArray<Kernels::Accumulator<double>> work(queue(), c.size());

            Kernels::SYCL::spmm(queue(), row.layout, transpose_of(row.transposed), device_pattern,
                                values.get(), nrhs, 2.0, device_b.get(),
                                row_major ? nrhs : in_rows, 1.0, device_c.get(),
                                row_major ? nrhs : out_rows, work.get(), {}).wait();
            Kernels::Reference::spmm(row.layout, transpose_of(row.transposed), host_pattern,
                                     a.values.data(), nrhs, 2.0, b.data(),
                                     row_major ? nrhs : in_rows, 1.0, c.data(),
                                     row_major ? nrhs : out_rows);

            EXPECT_EQ(device_c.values(), c);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLSpmm, ::testing::ValuesIn(spmm_rows()),
                                 spmm_row_name);
    } // namespace Test
} // namespace SushiBLAS
