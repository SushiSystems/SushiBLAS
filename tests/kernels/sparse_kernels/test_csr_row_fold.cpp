/**************************************************************************/
/* test_csr_row_fold.cpp                                                  */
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
 * @file test_csr_row_fold.cpp
 * @brief Tests that csr_row_fold sums the term of every stored entry of one row, in stored order.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/csr_row_fold.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a three-row matrix: row 0 has two entries, row 1 none, row 2 one. */
            struct FoldFixture
            {
                    std::vector<int64_t> offsets = {0, 2, 2, 3};     /**< The row offsets. */
                    std::vector<int64_t> columns = {0, 2, 1};        /**< The column of each entry. */
                    std::vector<double> values = {10.0, 100.0, 7.0}; /**< The value of each entry. */

                    /** @brief Returns the structure of the matrix. */
                    Kernels::CsrPattern<int64_t> pattern() const
                    {
                        return Kernels::CsrPattern<int64_t>{3, 3, 3, 0, offsets.data(),
                                                            columns.data()};
                    }
            };
        } // namespace

        TEST(Small_CsrRowFold, SumsTheTermOfEveryEntryOfTheRow)
        {
            const FoldFixture fixture;
            const std::vector<double> x = {1.0, 2.0, 3.0};

            const double first = Kernels::csr_row_fold<double>(
                fixture.pattern(), 0,
                [&](int64_t k) { return fixture.values[static_cast<std::size_t>(k)] *
                                        x[static_cast<std::size_t>(fixture.columns[static_cast<std::size_t>(k)])]; });

            EXPECT_EQ(first, 10.0 * 1.0 + 100.0 * 3.0);
        }

        TEST(Small_CsrRowFold, ARowWithoutEntriesFoldsToZero)
        {
            const FoldFixture fixture;

            EXPECT_EQ(Kernels::csr_row_fold<double>(fixture.pattern(), 1,
                                                    [](int64_t) { return 1.0; }),
                      0.0);
        }

        TEST(Small_CsrRowFold, VisitsTheEntriesInStoredOrder)
        {
            const FoldFixture fixture;
            std::vector<int64_t> visited;

            static_cast<void>(Kernels::csr_row_fold<double>(fixture.pattern(), 0, [&](int64_t k)
            {
                visited.push_back(k);
                return 0.0;
            }));

            EXPECT_EQ(visited, (std::vector<int64_t>{0, 1}));
        }
    } // namespace Test
} // namespace SushiBLAS
