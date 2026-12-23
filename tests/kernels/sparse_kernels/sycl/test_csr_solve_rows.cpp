/**************************************************************************/
/* test_csr_solve_rows.cpp                                                */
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
 * @file test_csr_solve_rows.cpp
 * @brief Tests that CsrSolveRows hands each row's entries over in storage order, under either base.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csr_solve_rows.hpp>
#include <SushiBLAS/sparse_kernels/sycl/solve_row.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds the values of [2 0 0; 3 4 0; 5 0 6], row by row.
            constexpr double K_VALUES[] = {2, 3, 4, 5, 6};
        } // namespace

        /// @brief Tests that a row's terms are its stored entries, first to last.
        TEST(Small_CsrSolveRows, ARowHandsOverItsEntriesInStorageOrder)
        {
            const std::int32_t offsets[] = {0, 1, 3, 5};
            const std::int32_t columns[] = {0, 0, 1, 0, 2};
            const Kernels::SYCL::CsrSolveRows<double, std::int32_t> rows{
                Kernels::CsrPattern<std::int32_t>{3, 3, 5, 0, offsets, columns}, K_VALUES};

            const Kernels::SYCL::SolveRow last = rows.row(2);

            EXPECT_EQ(rows.order(), 3);
            ASSERT_EQ(last.count, 2);
            EXPECT_EQ(rows.term(last, 0).column, 0);
            EXPECT_EQ(rows.term(last, 0).value, 5.0);
            EXPECT_EQ(rows.term(last, 1).column, 2);
            EXPECT_EQ(rows.term(last, 1).value, 6.0);
        }

        /// @brief Tests that a pattern whose indices start at one gives columns counted from zero.
        TEST(Small_CsrSolveRows, AOneBasedPatternGivesZeroBasedColumns)
        {
            const std::int64_t offsets[] = {1, 2, 4, 6};
            const std::int64_t columns[] = {1, 1, 2, 1, 3};
            const Kernels::SYCL::CsrSolveRows<double, std::int64_t> rows{
                Kernels::CsrPattern<std::int64_t>{3, 3, 5, 1, offsets, columns}, K_VALUES};

            const Kernels::SYCL::SolveRow middle = rows.row(1);

            ASSERT_EQ(middle.count, 2);
            EXPECT_EQ(rows.term(middle, 1).column, 1);
            EXPECT_EQ(rows.term(middle, 1).value, 4.0);
        }
    } // namespace Test
} // namespace SushiBLAS
