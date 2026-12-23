/**************************************************************************/
/* test_csc_solve_rows.cpp                                                */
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
 * @file test_csc_solve_rows.cpp
 * @brief Tests that CscSolveRows hands a column over in solve order and conjugates on request.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/sparse_kernels/sycl/csc_solve_rows.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>
#include <SushiBLAS/sparse_kernels/sycl/solve_row.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Names the element type of the matrix. */
            using Complex = std::complex<float>;

            /// @brief Holds where the columns of [2 0 0; 3i 4 0; 5 0 6i] start.
            constexpr std::uint32_t K_STARTS[] = {0, 3, 4, 5};

            /// @brief Holds the matrix column by column, each by ascending row.
            const Kernels::SYCL::CscEntry<Complex> K_ENTRIES[] = {
                {0, Complex(2, 0)}, {1, Complex(0, 3)}, {2, Complex(5, 0)},
                {1, Complex(4, 0)}, {2, Complex(0, 6)}};

            /** @brief Returns the rows of the transposed matrix. */
            [[nodiscard]] Kernels::SYCL::CscSolveRows<Complex> transposed_rows(bool conjugated,
                                                                               bool descending)
            {
                return {Kernels::SYCL::CscView<Complex>{3, K_STARTS, K_ENTRIES}, conjugated,
                        descending};
            }
        } // namespace

        /// @brief Tests that a solve from the first row down meets a column's rows ascending.
        TEST(Small_CscSolveRows, AnAscendingSolveMeetsTheColumnFromItsFirstRow)
        {
            const auto rows = transposed_rows(false, false);

            const Kernels::SYCL::SolveRow first = rows.row(0);

            EXPECT_EQ(rows.order(), 3);
            ASSERT_EQ(first.count, 3);
            EXPECT_EQ(rows.term(first, 0).column, 0);
            EXPECT_EQ(rows.term(first, 1).column, 1);
            EXPECT_EQ(rows.term(first, 1).value, Complex(0, 3));
            EXPECT_EQ(rows.term(first, 2).column, 2);
        }

        /// @brief Tests that a solve from the last row up meets a column's rows descending.
        TEST(Small_CscSolveRows, ADescendingSolveMeetsTheColumnFromItsLastRow)
        {
            const auto rows = transposed_rows(false, true);

            const Kernels::SYCL::SolveRow first = rows.row(0);

            EXPECT_EQ(rows.term(first, 0).column, 2);
            EXPECT_EQ(rows.term(first, 0).value, Complex(5, 0));
            EXPECT_EQ(rows.term(first, 2).column, 0);
        }

        /// @brief Tests that a conjugating view gives the conjugate of the stored value.
        TEST(Small_CscSolveRows, AConjugatedSolveReadsTheConjugateOfAnEntry)
        {
            const auto rows = transposed_rows(true, false);

            EXPECT_EQ(rows.term(rows.row(2), 0).value, Complex(0, -6));
        }
    } // namespace Test
} // namespace SushiBLAS
