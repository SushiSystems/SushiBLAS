/**************************************************************************/
/* test_part_kernel.cpp                                                   */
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
 * @file test_part_kernel.cpp
 * @brief Tests that part_operation names one operation per kernel of an operation.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/engine/part_kernel.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Stands for a kernel of one element type. */
            template<typename T>
            struct NamedKernel
            {
                /** @brief Returns an empty event. */
                static sycl::event run(const SushiRuntime::SplitPart&, SushiRuntime::span<const std::uint64_t>,
                                       sycl::queue&, SushiRuntime::span<const sycl::event>,
                                       SushiRuntime::BoundOperands)
                {
                    return sycl::event();
                }
            };

            /// @brief The operation the kernels run for.
            const SushiRuntime::OperationID K_OPERATION = SushiRuntime::OperationID(77u);
        } // namespace

        /** @brief Tests that two kernels of one operation run under two operations. */
        TEST(Small_PartKernel, TwoKernelsOfOneOperationGetTwoOperations)
        {
            EXPECT_NE(part_operation<NamedKernel<float>>(K_OPERATION),
                      part_operation<NamedKernel<double>>(K_OPERATION));
        }

        /** @brief Tests that one kernel of one operation always gets the same operation. */
        TEST(Small_PartKernel, OneKernelAlwaysGetsTheSameOperation)
        {
            EXPECT_EQ(part_operation<NamedKernel<float>>(K_OPERATION),
                      part_operation<NamedKernel<float>>(K_OPERATION));
        }

        /** @brief Tests that one kernel of two operations runs under two operations. */
        TEST(Small_PartKernel, OneKernelOfTwoOperationsGetsTwoOperations)
        {
            EXPECT_NE(part_operation<NamedKernel<float>>(K_OPERATION),
                      part_operation<NamedKernel<float>>(SushiRuntime::OperationID(78u)));
        }

        /** @brief Tests that the operation of a part is a named one. */
        TEST(Small_PartKernel, ThePartOperationIsNamed)
        {
            EXPECT_TRUE(part_operation<NamedKernel<float>>(K_OPERATION).is_named());
        }
    } // namespace Test
} // namespace SushiBLAS
