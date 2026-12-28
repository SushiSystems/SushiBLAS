/**************************************************************************/
/* test_map_task.cpp                                                      */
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
 * @file test_map_task.cpp
 * @brief Tests that a map task and a zip task give one result by every path they run on.
 * @author Mustafa Garip
 */

#include <array>
#include <iterator>
#include <algorithm>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/engine/kernel_run.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/functor_map/map_part.hpp>
#include <SushiBLAS/functor_map/map_task.hpp>
#include <SushiBLAS/functor_map/map_operand.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The element count; not a multiple of any vector width.
        constexpr std::size_t K_COUNT = 1027;

        /** @brief Returns a * b - a, applied element by element. */
        struct MultiplyLess
        {
            /** @brief Applies the operation to one pair of elements. */
            template<typename T>
            T operator()(T a, T b) const
            {
                return a * b - a;
            }
        };

        /** @brief Swaps two elements and negates the first. */
        struct SwapNegate
        {
            /** @brief Applies the update to one pair of elements in place. */
            template<typename T>
            void operator()(T& a, T& b) const
            {
                const T held = a;
                a = -b;
                b = held;
            }
        };

        /** @brief Runs the tasks on the host CPU queue. */
        class Medium_MapTask : public HostDeviceTest
        {

        };

        TEST_F(Medium_MapTask, BothPathsOfAMapTaskWriteTheSameElements)
        {
            const SharedArray<float> a(queue(), small_integers<float>(K_COUNT, 1));
            const SharedArray<float> b(queue(), small_integers<float>(K_COUNT, 2));
            SharedArray<float> by_reference(queue(), K_COUNT);
            SharedArray<float> by_sycl(queue(), K_COUNT);

            void* reference_table[3] = {a.get(), b.get(), by_reference.get()};
            void* sycl_table[3] = {a.get(), b.get(), by_sycl.get()};
            TaskDescription description;
            const auto task = Dispatch::Detail::make_operand_map_task<Dispatch::Domain::All>(
                description, Core::DataType::Float32, "test", "map", K_COUNT,
                Dispatch::Detail::MapOperand(OperandBinding{2, 0}), MultiplyLess{},
                Dispatch::Detail::MapOperand(OperandBinding{0, 0}),
                Dispatch::Detail::MapOperand(OperandBinding{1, 0}));

            task(KernelPairDispatcher(ExecutionMode::ForceReference, queue()), {},
                 SushiRuntime::BoundOperands::of_bytes(reference_table, 3)).wait();
            task(KernelPairDispatcher(ExecutionMode::ForceSYCL, queue()), {},
                 SushiRuntime::BoundOperands::of_bytes(sycl_table, 3)).wait();

            EXPECT_EQ(by_sycl.values(), by_reference.values());
            EXPECT_EQ(by_reference.get()[0], a.get()[0] * b.get()[0] - a.get()[0]);
        }

        TEST_F(Medium_MapTask, BothPathsOfAZipTaskLeaveTheSameElements)
        {
            const std::vector<double> first = small_integers<double>(K_COUNT, 3);
            const std::vector<double> second = small_integers<double>(K_COUNT, 4);
            SharedArray<double> ref_a(queue(), first);
            SharedArray<double> ref_b(queue(), second);
            SharedArray<double> sycl_a(queue(), first);
            SharedArray<double> sycl_b(queue(), second);

            void* reference_table[2] = {ref_a.get(), ref_b.get()};
            void* sycl_table[2] = {sycl_a.get(), sycl_b.get()};
            const Dispatch::Detail::ZipTask<Dispatch::Domain::All, SwapNegate, 2> task(
                Core::DataType::Float64, "test", "zip", K_COUNT,
                std::array<Dispatch::Detail::MapOperand, 2>{
                    Dispatch::Detail::MapOperand(OperandBinding{0, 0}),
                    Dispatch::Detail::MapOperand(OperandBinding{1, 0})},
                SwapNegate{});

            task(KernelPairDispatcher(ExecutionMode::ForceReference, queue()), {},
                 SushiRuntime::BoundOperands::of_bytes(reference_table, 2)).wait();
            task(KernelPairDispatcher(ExecutionMode::ForceSYCL, queue()), {},
                 SushiRuntime::BoundOperands::of_bytes(sycl_table, 2)).wait();

            EXPECT_EQ(sycl_a.values(), ref_a.values());
            EXPECT_EQ(sycl_b.values(), ref_b.values());
            std::vector<double> negated_second;
            std::transform(second.begin(), second.end(), std::back_inserter(negated_second),
                           [](double value) { return -value; });
            EXPECT_EQ(ref_a.values(), negated_second);
            EXPECT_EQ(ref_b.values(), first);
        }

        TEST_F(Medium_MapTask, ATaskOverBoundOperandsReadsTheTableOfEachRun)
        {
            constexpr std::size_t K_SKIPPED = 2;
            const SharedArray<float> a(queue(), small_integers<float>(K_COUNT + K_SKIPPED, 1));
            const SharedArray<float> b(queue(), small_integers<float>(K_COUNT, 2));
            SharedArray<float> out(queue(), K_COUNT);
            void* table[3] = {a.get(), b.get(), out.get()};

            TaskDescription description;
            const auto task = Dispatch::Detail::make_operand_map_task<Dispatch::Domain::All>(
                description, Core::DataType::Float32, "test", "map", K_COUNT,
                Dispatch::Detail::MapOperand(OperandBinding{2, 0}), MultiplyLess{},
                Dispatch::Detail::MapOperand(OperandBinding{0, K_SKIPPED * sizeof(float)}),
                Dispatch::Detail::MapOperand(OperandBinding{1, 0}));
            task(KernelPairDispatcher(ExecutionMode::ForceSYCL, queue()), {},
                 SushiRuntime::BoundOperands::of_bytes(table, 3)).wait();

            for (std::size_t i = 0; i < K_COUNT; ++i)
                EXPECT_EQ(out.get()[i], a.get()[i + K_SKIPPED] * b.get()[i] - a.get()[i + K_SKIPPED]);
        }

        TEST_F(Medium_MapTask, TheLaunchMemberOfAMapTaskWritesWhatItsPairFormWrites)
        {
            const SharedArray<float> a(queue(), small_integers<float>(K_COUNT, 1));
            const SharedArray<float> b(queue(), small_integers<float>(K_COUNT, 2));
            SharedArray<float> by_pair(queue(), std::vector<float>(K_COUNT, -1.0f));
            SharedArray<float> by_member(queue(), std::vector<float>(K_COUNT, -2.0f));
            void* pair_table[3] = {a.get(), b.get(), by_pair.get()};
            void* member_table[3] = {a.get(), b.get(), by_member.get()};
            TaskDescription description;
            const auto task = Dispatch::Detail::make_operand_map_task<Dispatch::Domain::All>(
                description, Core::DataType::Float32, "test", "map", K_COUNT,
                Dispatch::Detail::MapOperand(OperandBinding{2, 0}), MultiplyLess{},
                Dispatch::Detail::MapOperand(OperandBinding{0, 0}),
                Dispatch::Detail::MapOperand(OperandBinding{1, 0}));

            task(KernelPairDispatcher(ExecutionMode::ForceSYCL, queue()), {},
                 SushiRuntime::BoundOperands::of_bytes(pair_table, 3)).wait();
            queue().submit([&](sycl::handler& h)
            {
                KernelRun run(h, Device::profile_for(queue()),
                              SushiRuntime::BoundOperands::of_bytes(member_table, 3));
                task.launch(run);
            }).wait();

            EXPECT_EQ(by_member.values(), by_pair.values());
        }

        TEST_F(Medium_MapTask, TheLaunchMemberOfAZipTaskLeavesWhatItsPairFormLeaves)
        {
            const std::vector<double> first = small_integers<double>(K_COUNT, 3);
            const std::vector<double> second = small_integers<double>(K_COUNT, 4);
            SharedArray<double> pair_a(queue(), first);
            SharedArray<double> pair_b(queue(), second);
            SharedArray<double> member_a(queue(), first);
            SharedArray<double> member_b(queue(), second);
            void* pair_table[2] = {pair_a.get(), pair_b.get()};
            void* member_table[2] = {member_a.get(), member_b.get()};
            const Dispatch::Detail::ZipTask<Dispatch::Domain::All, SwapNegate, 2> task(
                Core::DataType::Float64, "test", "zip", K_COUNT,
                std::array<Dispatch::Detail::MapOperand, 2>{
                    Dispatch::Detail::MapOperand(OperandBinding{0, 0}),
                    Dispatch::Detail::MapOperand(OperandBinding{1, 0})},
                SwapNegate{});

            task(KernelPairDispatcher(ExecutionMode::ForceSYCL, queue()), {},
                 SushiRuntime::BoundOperands::of_bytes(pair_table, 2)).wait();
            queue().submit([&](sycl::handler& h)
            {
                KernelRun run(h, Device::profile_for(queue()),
                              SushiRuntime::BoundOperands::of_bytes(member_table, 2));
                task.launch(run);
            }).wait();

            EXPECT_EQ(member_a.values(), pair_a.values());
            EXPECT_EQ(member_b.values(), pair_b.values());
            EXPECT_EQ(member_b.values(), first);
        }
    } // namespace Test
} // namespace SushiBLAS
