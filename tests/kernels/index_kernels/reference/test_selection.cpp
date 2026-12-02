/**************************************************************************/
/* test_selection.cpp                                                     */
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
 * @file test_selection.cpp
 * @brief Tests the reference top_k_mask and select_rows against hand values.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/index_kernels/reference/selection.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_ReferenceSelection, TopKMaskMarksTheKLargestOfEachRow)
        {
            const std::vector<double> values{1, 5, 3, 6, 4, 2};
            std::vector<double> mask(6, -1.0);

            Kernels::Reference::top_k_mask<double>(Kernels::MatrixSpan{2, 3, 3, 1},
                                                   values.data(), 2,
                                                   Kernels::MatrixSpan{2, 3, 3, 1}, mask.data());

            EXPECT_EQ(mask, (std::vector<double>{0, 1, 1, 1, 1, 0}));
        }

        TEST(Small_ReferenceSelection, TopKMaskReadsAColumnMajorMatrix)
        {
            // The rows are (1, 5, 3) and (6, 4, 2), stored column by column.
            const std::vector<double> values{1, 6, 5, 4, 3, 2};
            std::vector<double> mask(6, -1.0);

            Kernels::Reference::top_k_mask<double>(Kernels::MatrixSpan{2, 3, 1, 2},
                                                   values.data(), 1,
                                                   Kernels::MatrixSpan{2, 3, 1, 2}, mask.data());

            EXPECT_EQ(mask, (std::vector<double>{0, 1, 1, 0, 0, 0}));
        }

        TEST(Small_ReferenceSelection, SelectRowsWritesTheSelectedRowsAndTheirCount)
        {
            const std::vector<double> mask{1, 0, 1, 1};
            std::vector<int32_t> index(2, -9);
            int32_t count = -9;

            Kernels::Reference::select_rows<double>(mask.data(), 4, 1, index.data(), 2, 1,
                                                    &count);

            EXPECT_EQ(index, (std::vector<int32_t>{0, 2}));
            EXPECT_EQ(count, 2);
        }
    } // namespace Test
} // namespace SushiBLAS
