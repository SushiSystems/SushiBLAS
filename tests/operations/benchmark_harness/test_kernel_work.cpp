/**************************************************************************/
/* test_kernel_work.cpp                                                   */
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
 * @file test_kernel_work.cpp
 * @brief Tests the work a row states for a kernel its body launches itself
 * @author Mustafa Garip
 * @see tests/operations/benchmark_harness/README.md
 */

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>

#include <SushiBLAS/benchmark_harness/kernel_work.hpp>
#include <SushiBLAS/benchmark_harness/result_row.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_KernelWork, AProductStatesItsOperationsAndTheBytesOfItsThreeMatrices)
        {
            Bench::RowWork work;

            Bench::state_product_work(work, GemmShape{2, 4, 3, 1, Core::DataType::Half, 0});

            ASSERT_TRUE(work.cost.has_value());
            EXPECT_EQ(work.cost->operations, 48.0);
            EXPECT_EQ(work.cost->read_bytes, 36.0);
            EXPECT_EQ(work.cost->written_bytes, 16.0);
            EXPECT_EQ(work.dispatches, 1.0);
            EXPECT_EQ(work.kernels, std::vector<std::string>{"blas.lvl3.gemm"});
        }

        TEST(Small_KernelWork, AnOperationWithNoRuleStatesItsNameAndNoCost)
        {
            Bench::RowWork work;

            Bench::state_kernel_work(work, "no.such.operation", CopyShape{}, 8.0, 8.0);

            EXPECT_FALSE(work.cost.has_value());
            EXPECT_EQ(work.kernels, std::vector<std::string>{"no.such.operation"});
        }
    } // namespace Test
} // namespace SushiBLAS
