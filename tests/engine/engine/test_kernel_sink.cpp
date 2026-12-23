/**************************************************************************/
/* test_kernel_sink.cpp                                                   */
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
 * @file test_kernel_sink.cpp
 * @brief Tests that the graph adapter of KernelSink adds one command group per task, builds it for
 *        the device it runs on and keeps the operands allocated until the node goes.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/api/data/device_index.hpp>
#include <SushiRuntime/api/graph/graph.hpp>
#include <SushiRuntime/api/runtime/advanced_controls.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/engine/graph_task_sink.hpp>
#include <SushiBLAS/engine/kernel_run.hpp>
#include <SushiBLAS/engine/kernel_sink.hpp>
#include <SushiBLAS/engine/node_stamp.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include "support/task_sink_subjects.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Records one kernel that writes the first element of a bound tensor. */
        class Medium_KernelSink : public ::testing::Test
        {
            protected:
                /** @brief States the task: its name, and the target as its one written and bound operand. */
                Medium_KernelSink() : target(sink_target_of(tensors))
                {
                    description.name = "kernel.probe";
                    operands.writes(target);
                    binding = operands.bind(target);
                }

                /** @brief Adds the kernel, which stores @p value and notes what its run held. */
                void add_store_of(float value)
                {
                    KernelSink& port = sink;
                    port.add_kernel(description, operands, NodeStamp(),
                                    [this, value](KernelRun& run)
                                    {
                                        float* const written =
                                            operand_address<float>(run.operands(), binding);
                                        seen_address = written;
                                        seen_profile = &run.profile();
                                        run.handler().single_task([written, value] { written[0] = value; });
                                    });
                }

                /// @brief Makes the target tensor.
                RuntimeTensorSubject tensors;

                /// @brief The tensor the kernel writes.
                Tensor target;

                /// @brief What the task states about itself.
                TaskDescription description;

                /// @brief The one operand of the task.
                OperandSet operands;

                /// @brief How the body finds the target.
                OperandBinding binding;

                /// @brief The address the last run of the body was handed.
                const void* seen_address = nullptr;

                /// @brief The profile the last run of the body was handed.
                const Device::Profile* seen_profile = nullptr;

                /// @brief The graph the adapter records on; after what its body writes.
                SushiRuntime::Graph graph = TestEnvironment::runtime().graph();

                /// @brief The adapter under test.
                GraphTaskSink sink{graph.recorder()};
        };

        /** @brief Tests that a kernel adds one node and builds nothing before the run. */
        TEST_F(Medium_KernelSink, AKernelAddsOneNode)
        {
            add_store_of(2.0f);

            EXPECT_EQ(sink.node_count(), std::size_t{1});
            EXPECT_EQ(seen_profile, nullptr);
        }

        /** @brief Tests that the body is handed the profile of the runtime's device and the address bound there. */
        TEST_F(Medium_KernelSink, TheBodyIsBuiltForTheDeviceItRunsOn)
        {
            const sycl::device device =
                TestEnvironment::runtime().advanced().queue(SushiRuntime::DeviceIndex{0}).get_device();
            add_store_of(2.0f);

            const auto ran = graph.run();

            ASSERT_TRUE(ran) << ran.error().message;
            EXPECT_EQ(seen_profile, &Device::profile_for(device));
            EXPECT_EQ(seen_address, target.data());
            EXPECT_EQ(target.data_as<float>()[0], 2.0f);
        }

        /** @brief Tests that the node owns a reference to the operand's storage until the graph drops it. */
        TEST_F(Medium_KernelSink, TheNodeKeepsItsOperandsAllocated)
        {
            const auto before = target.storage->ref_count();
            add_store_of(2.0f);
            const auto recorded = target.storage->ref_count();

            graph.clear();

            EXPECT_GT(recorded, before);
            EXPECT_EQ(target.storage->ref_count(), before);
        }
    } // namespace Test
} // namespace SushiBLAS
