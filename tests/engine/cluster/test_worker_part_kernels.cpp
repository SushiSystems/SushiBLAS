/**************************************************************************/
/* test_worker_part_kernels.cpp                                           */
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
 * @file test_worker_part_kernels.cpp
 * @brief Tests that register_part_kernels() gives a registry every kernel of a table.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiRuntime/distributed/kernel_registry.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/engine/part_kernel_table.hpp>

#include <SushiBLAS/cluster/worker_part_kernels.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using SushiRuntime::Distributed::KernelRegistry;

            /** @brief Submits nothing and returns an empty event. */
            sycl::event empty_kernel(const SushiRuntime::SplitPart&,
                                     SushiRuntime::span<const std::uint64_t>, sycl::queue&,
                                     SushiRuntime::span<const sycl::event>,
                                     SushiRuntime::BoundOperands)
            {
                return sycl::event();
            }
        } // namespace

        /** @brief Tests that the part kernels of the registry are the operations of the table. */
        TEST(Small_WorkerPartKernels, ARegistryTakesEveryKernelOfTheTable)
        {
            PartKernelTable table;
            table.add(SushiRuntime::OperationID(91u), &empty_kernel);
            table.add(SushiRuntime::OperationID(95u), &empty_kernel);
            const auto kernels = SushiRuntime::make_sushi<KernelRegistry>();

            register_part_kernels(table, *kernels);

            EXPECT_TRUE(kernels->has_part_kernel(SushiRuntime::OperationID(91u)));
            EXPECT_TRUE(kernels->has_part_kernel(SushiRuntime::OperationID(95u)));
            EXPECT_FALSE(kernels->has_part_kernel(SushiRuntime::OperationID(92u)));
        }
    } // namespace Test
} // namespace SushiBLAS
