/**************************************************************************/
/* test_sptrsv_levels.cpp                                                 */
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
 * @file test_sptrsv_levels.cpp
 * @brief Tests Kahn DAG level-set partitioning of triangular CSR matrices without a device.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/sparse_kernels/triangle_index.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Tests that a diagonal matrix partitions into one parallel level of all rows. */
        TEST(Small_SptrsvLevels, DiagonalMatrixProducesOneParallelLevel)
        {
            const std::vector<int32_t> offsets{0, 1, 2, 3, 4};
            const std::vector<int32_t> cols{0, 1, 2, 3};

            const Kernels::Indexing::SptrsvLevels levels =
                Kernels::Indexing::build_sptrsv_levels(true, 4, offsets.data(), cols.data());

            EXPECT_EQ(levels.level_count(), std::size_t{1});
            EXPECT_EQ(levels.level_offsets, (std::vector<int64_t>{0, 4}));
            EXPECT_EQ(levels.level_rows, (std::vector<int64_t>{0, 1, 2, 3}));
        }

        /** @brief Tests that a lower diamond DAG places independent rows in the same level. */
        TEST(Small_SptrsvLevels, LowerDiamondGroupsIndependentRowsInOneLevel)
        {
            // Row 0: diag; Row 1: depends on 0; Row 2: depends on 0; Row 3: depends on 1 and 2.
            const std::vector<int32_t> offsets{0, 1, 3, 5, 8};
            const std::vector<int32_t> cols{0, 0, 1, 0, 2, 1, 2, 3};

            const Kernels::Indexing::SptrsvLevels levels =
                Kernels::Indexing::build_sptrsv_levels(true, 4, offsets.data(), cols.data());

            EXPECT_EQ(levels.level_count(), std::size_t{3});
            EXPECT_EQ(levels.level_offsets, (std::vector<int64_t>{0, 1, 3, 4}));
            EXPECT_EQ(levels.level_rows, (std::vector<int64_t>{0, 1, 2, 3}));
        }
    } // namespace Test
} // namespace SushiBLAS
