/**************************************************************************/
/* test_matrix_block_task.cpp                                             */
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
 * @file test_matrix_block_task.cpp
 * @brief Tests that an operand of a block finds element (e, k) in either storage order.
 * @author Mustafa Garip
 */

#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_MatrixOperand, AnElementLiesItsEdgeAndItsDepthStrideFromTheFirst)
        {
            const std::vector<sycl::half> matrix(64);
            const Kernels::SYCL::Detail::MatrixOperand by_depth{
                matrix.data(), Kernels::OperandAccess{8, 1, false}, 0, 8};
            const Kernels::SYCL::Detail::MatrixOperand by_edge{
                matrix.data(), Kernels::OperandAccess{1, 8, false}, 0, 8};

            EXPECT_EQ(by_depth.at(3, 5), matrix.data() + 29);
            EXPECT_EQ(by_edge.at(3, 5), matrix.data() + 43);
        }
    } // namespace Test
} // namespace SushiBLAS
