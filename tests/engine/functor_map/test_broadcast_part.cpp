/**************************************************************************/
/* test_broadcast_part.cpp                                                */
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
 * @file test_broadcast_part.cpp
 * @brief Tests the split a broadcast task states and the kernel one of its parts runs.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>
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

#include <SushiBLAS/functor_map/broadcast_part.hpp>
#include <SushiBLAS/functor_map/broadcast_task.hpp>
#include <SushiBLAS/functor_map/map_operand.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns x * row + column: row selected by the outer index, column by the inner one. */
            struct ScaleShift
            {
                /** @brief Applies the operation to one element and its two vector elements. */
                template<typename T>
                T operator()(T x, T row, T column) const
                {
                    return x * row + column;
                }
            };

            /// @brief The operation the broadcasts of these tests record under.
            const SushiRuntime::OperationID K_OPERATION = SushiRuntime::OperationID(516u);

            /// @brief The extent of the outer index.
            constexpr std::size_t K_OUTER = 6;

            /// @brief The extent of the inner index.
            constexpr std::size_t K_INNER = 4;

            /**
             * @brief Returns the binding of a [6, 4] float broadcast: A in slot 0, 16 bytes in; a
             *        vector the outer index selects from in slot 1; one the inner index selects from
             *        in slot 2, 8 bytes in; the output in slot 3.
             */
            [[nodiscard]] Dispatch::Detail::BroadcastBinding<2> binding(std::size_t out_slot = 3)
            {
                using Dispatch::Detail::MapOperand;
                return Dispatch::Detail::BroadcastBinding<2>{
                    K_OUTER,
                    MapOperand(OperandBinding{out_slot, 0}),
                    MapOperand(OperandBinding{0, 16}),
                    {MapOperand(OperandBinding{1, 0}), MapOperand(OperandBinding{2, 8})},
                    K_INNER,
                    {Dispatch::BroadcastIndex::Outer, Dispatch::BroadcastIndex::Inner}};
            }

            /** @brief Returns the split of the float ScaleShift broadcast of binding(). */
            [[nodiscard]] StatedSplit scale_shift_split()
            {
                return *Dispatch::Detail::make_broadcast_split<Dispatch::Domain::All>(
                    K_OPERATION, Core::DataType::Float32, binding(), ScaleShift{});
            }

            /// @brief Outer indices [2, 5).
            const SushiRuntime::SplitPart K_PART{0, 2, 5, 0, 1};
        } // namespace

        /** @brief Tests that a broadcast is cut along its outer index, any cut allowed. */
        TEST(Small_BroadcastPart, ABroadcastIsCutAlongItsOuterIndex)
        {
            const StatedSplit stated = scale_shift_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            EXPECT_EQ(split.extent, std::uint64_t{K_OUTER});
            EXPECT_EQ(split.grain, std::uint64_t{1});
        }

        /**
         * @brief Tests that a part writes its rows of the output, reads its rows of A and its
         *        elements of the outer vector, and reads the inner vector whole.
         */
        TEST(Small_BroadcastPart, APartReadsTheBandOfWhatVariesAndTheWholeOfWhatIsReused)
        {
            const StatedSplit stated = scale_shift_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            EXPECT_EQ(split.writes.at(0).operand, std::uint32_t{3});
            EXPECT_EQ(split.writes.at(0).map.region_of(K_PART), (SushiRuntime::ByteRuns{32, 48, 48, 1}));
            EXPECT_EQ(split.reads.at(0).operand, std::uint32_t{0});
            EXPECT_EQ(split.reads.at(0).map.region_of(K_PART), (SushiRuntime::ByteRuns{16 + 32, 48, 48, 1}));
            EXPECT_EQ(split.reads.at(1).operand, std::uint32_t{1});
            EXPECT_EQ(split.reads.at(1).map.region_of(K_PART), (SushiRuntime::ByteRuns{8, 12, 12, 1}));
            EXPECT_EQ(split.reads.at(2).operand, std::uint32_t{2});
            EXPECT_EQ(split.reads.at(2).map.region_of(K_PART), (SushiRuntime::ByteRuns{0, 8 + 16, 8 + 16, 1}));
        }

        /**
         * @brief Tests that an outer index costs an operation per element of its row and the bytes
         *        of its rows of out and A and its element of the outer vector, and that a part
         *        reads the inner vector once.
         */
        TEST(Small_BroadcastPart, AnOuterIndexCostsItsRowAndAPartTheReusedVectorOnce)
        {
            const StatedSplit stated = scale_shift_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            EXPECT_EQ(split.cost.operations_of(K_PART), std::uint64_t{3 * 4});
            EXPECT_EQ(split.cost.bytes_of(K_PART), std::uint64_t{3 * (16 + 16 + 4) + 16});
        }

        /** @brief Tests that an operand past slot 255 does not fit the parameters and states no split. */
        TEST(Small_BroadcastPart, AnOperandPastSlot255StatesNoSplit)
        {
            EXPECT_FALSE(Dispatch::Detail::make_broadcast_split<Dispatch::Domain::All>(
                             K_OPERATION, Core::DataType::Float32, binding(256), ScaleShift{})
                             .has_value());
        }

        /** @brief Runs broadcast parts on the host queue. */
        class Medium_BroadcastPart : public HostDeviceTest
        {

        };

        /** @brief Tests that the part over outer indices [2, 5) writes those rows as the host loop does, and no other. */
        TEST_F(Medium_BroadcastPart, APartWritesExactlyItsRowsAsTheHostLoopDoes)
        {
            constexpr float K_SENTINEL = -999.0f;
            std::vector<float> a_values(4 + K_OUTER * K_INNER, 0.0f);
            for (std::size_t i = 0; i < K_OUTER * K_INNER; ++i)
                a_values[4 + i] = static_cast<float>(i);
            const std::vector<float> row_values{1, 2, 3, 4, 5, 6};
            const std::vector<float> column_values{0, 0, 10, 20, 30, 40};
            const SharedArray<float> a(queue(), a_values);
            const SharedArray<float> row(queue(), row_values);
            const SharedArray<float> column(queue(), column_values);
            SharedArray<float> out(queue(), std::vector<float>(K_OUTER * K_INNER, K_SENTINEL));
            void* table[4] = {a.get(), row.get(), column.get(), out.get()};
            const StatedSplit stated = scale_shift_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            stated.kernel(K_PART,
                          SushiRuntime::span<const std::uint64_t>(split.parameters.data(), split.parameters.size()),
                          queue(), SushiRuntime::span<const sycl::event>(),
                          SushiRuntime::BoundOperands::of_bytes(table, 4))
                .wait();

            std::vector<float> expected(K_OUTER * K_INNER, K_SENTINEL);
            for (std::size_t o = 2; o < 5; ++o)
            {
                for (std::size_t n = 0; n < K_INNER; ++n)
                    expected[o * K_INNER + n] = a_values[4 + o * K_INNER + n] * row_values[o] + column_values[2 + n];
            }
            EXPECT_EQ(out.values(), expected);
        }
    } // namespace Test
} // namespace SushiBLAS
