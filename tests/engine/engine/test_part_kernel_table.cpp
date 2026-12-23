/**************************************************************************/
/* test_part_kernel_table.cpp                                             */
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
 * @file test_part_kernel_table.cpp
 * @brief Tests that PartKernelTable keeps the first kernel of an operation, lists it and runs a part through it.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/result.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/engine/part_kernel_table.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The end of the last part the counting kernel ran, or 0 before any.
            std::uint64_t last_part_end = 0;

            /** @brief Records the end of its part and returns an empty event. */
            sycl::event counting_kernel(const SushiRuntime::SplitPart& part, SushiRuntime::span<const std::uint64_t>,
                                        sycl::queue&, SushiRuntime::span<const sycl::event>,
                                        SushiRuntime::BoundOperands)
            {
                last_part_end = part.end;
                return sycl::event();
            }

            /** @brief Records nothing and returns an empty event. */
            sycl::event other_kernel(const SushiRuntime::SplitPart&, SushiRuntime::span<const std::uint64_t>,
                                     sycl::queue&, SushiRuntime::span<const sycl::event>,
                                     SushiRuntime::BoundOperands)
            {
                return sycl::event();
            }

            /// @brief The operation the tests register.
            const SushiRuntime::OperationID K_OPERATION = SushiRuntime::OperationID(91u);
        } // namespace

        /** @brief Tests that an added operation has a kernel and an unknown one has none. */
        TEST(Small_PartKernelTable, AnAddedOperationHasAKernel)
        {
            PartKernelTable table;
            table.add(K_OPERATION, &counting_kernel);

            EXPECT_TRUE(table.has(K_OPERATION));
            EXPECT_FALSE(table.has(SushiRuntime::OperationID(92u)));
        }

        /** @brief Tests that adding an operation twice keeps one entry. */
        TEST(Small_PartKernelTable, AddingAnOperationTwiceKeepsOneEntry)
        {
            PartKernelTable table;
            table.add(K_OPERATION, &counting_kernel);
            table.add(K_OPERATION, &other_kernel);

            EXPECT_EQ(table.size(), std::size_t{1});
        }

        /** @brief Tests that the entries are every operation with its kernel, by rising operation value. */
        TEST(Small_PartKernelTable, TheEntriesAreEveryKernelByRisingOperation)
        {
            PartKernelTable table;
            table.add(SushiRuntime::OperationID(95u), &other_kernel);
            table.add(K_OPERATION, &counting_kernel);

            const std::vector<PartKernelEntry> entries = table.entries();

            ASSERT_EQ(entries.size(), std::size_t{2});
            EXPECT_EQ(entries[0].operation, K_OPERATION);
            EXPECT_EQ(entries[0].kernel, &counting_kernel);
            EXPECT_EQ(entries[1].operation, SushiRuntime::OperationID(95u));
            EXPECT_EQ(entries[1].kernel, &other_kernel);
        }

        /** @brief Tests that a part runs through the first kernel added under its operation. */
        TEST(Medium_PartKernelTable, APartRunsThroughTheFirstKernelAdded)
        {
            PartKernelTable table;
            table.add(K_OPERATION, &counting_kernel);
            table.add(K_OPERATION, &other_kernel);
            last_part_end = 0;

            const SushiRuntime::Result<sycl::event> ran = table.submit(
                K_OPERATION, SushiRuntime::span<const std::uint64_t>(), SushiRuntime::SplitPart{0, 3, 7, 0, 1},
                TestEnvironment::queue(), SushiRuntime::span<const sycl::event>(), SushiRuntime::BoundOperands());

            EXPECT_TRUE(static_cast<bool>(ran));
            EXPECT_EQ(last_part_end, std::uint64_t{7});
        }

        /** @brief Tests that a part of an operation without a kernel is refused. */
        TEST(Medium_PartKernelTable, APartOfAnUnknownOperationIsRefused)
        {
            const PartKernelTable table;

            const SushiRuntime::Result<sycl::event> ran = table.submit(
                K_OPERATION, SushiRuntime::span<const std::uint64_t>(), SushiRuntime::SplitPart{0, 0, 1, 0, 1},
                TestEnvironment::queue(), SushiRuntime::span<const sycl::event>(), SushiRuntime::BoundOperands());

            EXPECT_FALSE(static_cast<bool>(ran));
        }
    } // namespace Test
} // namespace SushiBLAS
