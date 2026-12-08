/**************************************************************************/
/* test_zip_part.cpp                                                      */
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
 * @file test_zip_part.cpp
 * @brief Tests the split an in-place zip task states and the kernel one of its parts runs.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/byte_runs.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/functor_map/map_operand.hpp>
#include <SushiBLAS/functor_map/zip_part.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Adds the second element to the first and doubles the second. */
            struct AddAndDouble
            {
                /** @brief Applies the update to one pair of elements in place. */
                template<typename T>
                void operator()(T& a, T& b) const
                {
                    a = a + b;
                    b = b + b;
                }
            };

            /// @brief The operands, in slots 0 and 1.
            const std::array<Dispatch::Detail::MapOperand, 2> K_OPERANDS{
                Dispatch::Detail::MapOperand(OperandBinding{0, 0}), Dispatch::Detail::MapOperand(OperandBinding{1, 0})};

            /** @brief Returns the split of a float AddAndDouble over 8 elements. */
            [[nodiscard]] StatedSplit add_and_double_split()
            {
                return *Dispatch::Detail::make_zip_split<Dispatch::Domain::All>(
                    SushiRuntime::OperationID(616u), Core::DataType::Float32, 8, K_OPERANDS, AddAndDouble{});
            }

            /// @brief Elements [2, 5).
            const SushiRuntime::SplitPart K_PART{0, 2, 5, 0, 1};
        } // namespace

        /** @brief Tests that a part reads and writes its band of every operand. */
        TEST(Small_ZipPart, APartReadsAndWritesItsBandOfEveryOperand)
        {
            const StatedSplit stated = add_and_double_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            ASSERT_EQ(split.writes.size(), std::size_t{2});
            EXPECT_EQ(split.reads, split.writes);
            EXPECT_EQ(split.writes[1].operand, std::uint32_t{1});
            EXPECT_EQ(split.writes[1].map.region_of(K_PART), (SushiRuntime::ByteRuns{8, 12, 12, 1}));
        }

        /** @brief Runs zip parts on the host queue. */
        class Medium_ZipPart : public HostDeviceTest
        {

        };

        /** @brief Tests that the part over elements [2, 5) updates those elements of both operands and no other. */
        TEST_F(Medium_ZipPart, APartUpdatesExactlyTheElementsItsMapNames)
        {
            SharedArray<float> a(queue(), std::vector<float>(8, 1.0f));
            SharedArray<float> b(queue(), std::vector<float>(8, 2.0f));
            void* table[2] = {a.get(), b.get()};
            const StatedSplit stated = add_and_double_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            stated.kernel(K_PART,
                          SushiRuntime::span<const std::uint64_t>(split.parameters.data(), split.parameters.size()),
                          queue(), SushiRuntime::span<const sycl::event>(),
                          SushiRuntime::BoundOperands::of_bytes(table, 2))
                .wait();

            EXPECT_EQ(a.values(), (std::vector<float>{1, 1, 3, 3, 3, 1, 1, 1}));
            EXPECT_EQ(b.values(), (std::vector<float>{2, 2, 4, 4, 4, 2, 2, 2}));
        }
    } // namespace Test
} // namespace SushiBLAS
