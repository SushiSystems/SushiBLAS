/**************************************************************************/
/* test_map_part.cpp                                                      */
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
 * @file test_map_part.cpp
 * @brief Tests the split a map task states and the kernel one of its parts runs.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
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
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/functor_map/map_operand.hpp>
#include <SushiBLAS/functor_map/map_part.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns scale * a + b, with the scale a part carries. */
            struct ScaledSum
            {
                float scale; /**< The factor of a. */

                /** @brief Applies the operation to one pair of elements. */
                template<typename T>
                T operator()(T a, T b) const
                {
                    return static_cast<T>(scale) * a + b;
                }
            };

            /** @brief Holds a vector, so a part's parameters cannot carry it. */
            struct HeapHolding
            {
                std::vector<float> table; /**< Heap state. */

                /** @brief Returns its input. */
                template<typename T>
                T operator()(T a) const
                {
                    return a;
                }
            };

            /// @brief The operation the maps of these tests record under.
            const SushiRuntime::OperationID K_OPERATION = SushiRuntime::OperationID(515u);

            /// @brief The output, in slot 2.
            const Dispatch::Detail::MapOperand K_OUT{OperandBinding{2, 0}};

            /// @brief The inputs, in slots 0 and 1; the first starts 8 bytes in.
            const std::array<Dispatch::Detail::MapOperand, 2> K_INS{
                Dispatch::Detail::MapOperand(OperandBinding{0, 8}), Dispatch::Detail::MapOperand(OperandBinding{1, 0})};

            /** @brief Returns the split of a float ScaledSum over 10 elements. */
            [[nodiscard]] StatedSplit scaled_sum_split()
            {
                return *Dispatch::Detail::make_map_split<Dispatch::Domain::All>(
                    K_OPERATION, Core::DataType::Float32, 10, K_OUT, K_INS, ScaledSum{2.0f});
            }

            /// @brief Elements [3, 7).
            const SushiRuntime::SplitPart K_PART{0, 3, 7, 0, 1};
        } // namespace

        /** @brief Tests that a map is cut along its elements, any cut allowed. */
        TEST(Small_MapPart, AMapIsCutAlongItsElements)
        {
            const StatedSplit stated = scaled_sum_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            EXPECT_EQ(split.extent, std::uint64_t{10});
            EXPECT_EQ(split.grain, std::uint64_t{1});
        }

        /** @brief Tests that a part writes its band of the output and reads its band of each input. */
        TEST(Small_MapPart, APartTouchesItsBandOfEachOperand)
        {
            const StatedSplit stated = scaled_sum_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            EXPECT_EQ(split.writes.at(0).operand, std::uint32_t{2});
            EXPECT_EQ(split.writes.at(0).map.region_of(K_PART), (SushiRuntime::ByteRuns{12, 16, 16, 1}));
            EXPECT_EQ(split.reads.at(0).map.region_of(K_PART), (SushiRuntime::ByteRuns{8 + 12, 16, 16, 1}));
            EXPECT_EQ(split.reads.at(1).operand, std::uint32_t{1});
        }

        /** @brief Tests that an element costs one operation and the bytes of three operands. */
        TEST(Small_MapPart, AnElementCostsOneOperationAndThreeElementsMoved)
        {
            const StatedSplit stated = scaled_sum_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            EXPECT_EQ(split.cost.operations_of(K_PART), std::uint64_t{4});
            EXPECT_EQ(split.cost.bytes_of(K_PART), std::uint64_t{4 * 3 * 4});
        }

        /** @brief Tests that a functor with heap state states no split. */
        TEST(Small_MapPart, AFunctorWithHeapStateStatesNoSplit)
        {
            const std::array<Dispatch::Detail::MapOperand, 1> in{K_INS[0]};

            EXPECT_FALSE(Dispatch::Detail::make_map_split<Dispatch::Domain::All>(
                             K_OPERATION, Core::DataType::Float32, 10, K_OUT, in, HeapHolding{})
                             .has_value());
        }

        /** @brief Tests that an operand past slot 255 states no split. */
        TEST(Small_MapPart, AnOperandPastSlot255StatesNoSplit)
        {
            const Dispatch::Detail::MapOperand far_out{OperandBinding{256, 0}};

            EXPECT_FALSE(Dispatch::Detail::make_map_split<Dispatch::Domain::All>(
                             K_OPERATION, Core::DataType::Float32, 10, far_out, K_INS, ScaledSum{2.0f})
                             .has_value());
        }

        /** @brief Runs map parts on the host queue. */
        class Medium_MapPart : public HostDeviceTest
        {

        };

        /** @brief Tests that the part over elements [3, 7) writes those elements and no other. */
        TEST_F(Medium_MapPart, APartWritesExactlyTheBytesItsMapNames)
        {
            constexpr float K_SENTINEL = -999.0f;
            const SharedArray<float> a(queue(), std::vector<float>{0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10});
            const SharedArray<float> b(queue(), std::vector<float>(10, 1.0f));
            SharedArray<float> out(queue(), std::vector<float>(10, K_SENTINEL));
            void* table[3] = {a.get(), b.get(), out.get()};
            const StatedSplit stated = scaled_sum_split();
            const SushiRuntime::NodeSplit& split = *stated.split;

            stated.kernel(K_PART,
                          SushiRuntime::span<const std::uint64_t>(split.parameters.data(), split.parameters.size()),
                          queue(), SushiRuntime::span<const sycl::event>(),
                          SushiRuntime::BoundOperands::of_bytes(table, 3))
                .wait();

            EXPECT_EQ(out.values(), (std::vector<float>{K_SENTINEL, K_SENTINEL, K_SENTINEL, 9, 11, 13, 15,
                                                        K_SENTINEL, K_SENTINEL, K_SENTINEL}));
        }
    } // namespace Test
} // namespace SushiBLAS
