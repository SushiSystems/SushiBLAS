/**************************************************************************/
/* test_tiled_operand.cpp                                                 */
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
 * @file test_tiled_operand.cpp
 * @brief Tests the part of an operand that a block of one batch entry reads.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_TiledOperand, ABlockStartsAtItsBatchEntryAndKeepsTheExtents)
        {
            const std::vector<float> matrices(96);
            const Kernels::SYCL::Detail::TiledOperand<float, Kernels::OperandAccess> operand{
                matrices.data(), Kernels::OperandAccess{8, 1, false}, 32, 4};

            const auto block = operand.block(2, 128, 150, 38);

            EXPECT_EQ(block.data, matrices.data() + 64);
            EXPECT_EQ(block.access.row, 8);
            EXPECT_EQ(block.edge0, 128);
            EXPECT_EQ(block.edge_end, 150);
            EXPECT_EQ(block.depth_end, 38);
            EXPECT_EQ(block.width, 4);
        }
    } // namespace Test
} // namespace SushiBLAS
