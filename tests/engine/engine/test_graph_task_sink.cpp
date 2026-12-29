/**************************************************************************/
/* test_graph_task_sink.cpp                                               */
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
 * @file test_graph_task_sink.cpp
 * @brief Tests that GraphTaskSink adds one node to its recorder for each task and hands the runtime
 *        what the task promises of its work.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <memory>
#include <string>
#include <vector>

#include <sycl/sycl.hpp>
#include <gtest/gtest.h>
#include <SushiRuntime/api/graph/graph.hpp>
#include <SushiRuntime/machine/band_map.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/report/run_report.hpp>

#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/engine/node_stamp.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/graph_task_sink.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/pair_run.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/part_kernel_table.hpp>
#include "support/replaying_backend.hpp"
#include "support/task_sink_subjects.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Builds a graph and an adapter over its recorder. */
        class Medium_GraphTaskSinkTest : public ::testing::Test
        {
            protected:
                /// @brief The graph the adapter records on.
                SushiRuntime::Graph graph = TestEnvironment::runtime().graph();

                /// @brief The adapter under test.
                GraphTaskSink sink{graph.recorder()};

                /// @brief Makes the tensor the tasks write.
                RuntimeTensorSubject tensors;
        };

        /** @brief Tests that a task adds exactly one node to the recorder. */
        TEST_F(Medium_GraphTaskSinkTest, ATaskAddsOneNode)
        {
            const Tensor target = sink_target_of(tensors);
            TaskDescription description;
            description.name = "graph.one_node";
            OperandSet operands;
            operands.writes(target);
            ASSERT_EQ(sink.node_count(), std::size_t{0});

            sink.add_pair(description, operands, ExecutionMode::Auto, NodeStamp(),
                          [](PairRun&)
                          {
                          });

            EXPECT_EQ(sink.node_count(), std::size_t{1});
        }

        /** @brief Tests that a task that bound an operand reads its address from the table the runtime bound. */
        TEST_F(Medium_GraphTaskSinkTest, ABoundOperandReachesTheBodyThroughTheRun)
        {
            const Tensor target = sink_target_of(tensors);
            TaskDescription description;
            description.name = "graph.bound";
            OperandSet operands;
            operands.writes(target);
            const OperandBinding binding = operands.bind(target);
            std::size_t bound_count = 0;
            const void* seen = nullptr;

            sink.add_pair(description, operands, ExecutionMode::ForceReference, NodeStamp(),
                          [&](PairRun& run)
                          {
                              bound_count = run.operands().size();
                              seen = operand_address<const std::byte>(run.operands(), binding);
                          });
            const auto ran = graph.run();

            ASSERT_TRUE(ran) << ran.error().message;
            EXPECT_EQ(bound_count, std::size_t{1});
            EXPECT_EQ(seen, target.data());
        }

        /** @brief Tests that a task that bound nothing gets an empty table. */
        TEST_F(Medium_GraphTaskSinkTest, ATaskThatBoundNothingGetsNoBoundOperands)
        {
            const Tensor target = sink_target_of(tensors);
            TaskDescription description;
            description.name = "graph.unbound";
            OperandSet operands;
            operands.writes(target);
            std::size_t bound_count = 1;

            sink.add_pair(description, operands, ExecutionMode::ForceReference, NodeStamp(),
                          [&](PairRun& run)
                          {
                              bound_count = run.operands().size();
                          });
            const auto ran = graph.run();

            ASSERT_TRUE(ran) << ran.error().message;
            EXPECT_EQ(bound_count, std::size_t{0});
        }

        /** @brief Holds what the runs of one recording did. */
        struct RepeatedRuns
        {
            std::size_t body_calls = 0;           /**< How often the runtime called the body. */
            SushiRuntime::ExecutionLayer layer{}; /**< The layer the last run reported. */
            float written = 0.0f;                 /**< The first element after the last run. */
        };

        /** @brief Records one body that clears a tensor and runs the recording several times. */
        class GraphTaskSinkPromise : public Medium_GraphTaskSinkTest
        {
            protected:
                /**
                 * @brief Runs one recording three times with replay allowed.
                 * @param promises Whether the task states that its body submits fixed work.
                 */
                [[nodiscard]] RepeatedRuns run_three_times(ExecutionMode mode, bool promises)
                {
                    Tensor target = sink_target_of(tensors);
                    target.data_as<float>()[0] = 7.0f;
                    TaskDescription description;
                    description.name = "graph.clear";
                    description.submits_fixed_work = promises;
                    OperandSet operands;
                    operands.writes(target);
                    const OperandBinding binding = operands.bind(target);
                    RepeatedRuns runs;

                    sink.add_pair(description, operands, mode, NodeStamp(),
                                  [&runs, binding](PairRun& run)
                                  {
                                      ++runs.body_calls;
                                      float* const written =
                                          operand_address<float>(run.operands(), binding);
                                      run.finish(run.dispatcher().run(
                                          run.dependencies(), [written] { written[0] = 0.0f; },
                                          [written](sycl::queue& queue,
                                                    const std::vector<sycl::event>& deps)
                                          {
                                              return queue.memset(written, 0, sizeof(float), deps);
                                          }));
                                  });
                    graph.allow_replay(true);
                    SushiRuntime::RunReport report;
                    for (int run = 0; run < 3; ++run)
                        EXPECT_TRUE(graph.run(report));
                    runs.layer = report.layer;
                    runs.written = target.data_as<float>()[0];
                    return runs;
                }
        };

        /** @brief Runs bodies the runtime calls at every run. */
        using Medium_GraphTaskSinkEveryRun = GraphTaskSinkPromise;

        /**
         * @brief Runs bodies a command graph records; skipped where a replay is not certain.
         */
        class Medium_GraphTaskSinkReplay : public GraphTaskSinkPromise
        {
            protected:
                void SetUp() override
                {
                    if (!must_replay_on_first_device(TestEnvironment::runtime()))
                        GTEST_SKIP() << "the device is not a CUDA one, and its driver may refuse";
                }
        };

        TEST_F(Medium_GraphTaskSinkReplay, ABodyThatPromisesFixedWorkIsReplayed)
        {
            const RepeatedRuns runs = run_three_times(ExecutionMode::ForceSYCL, true);

            EXPECT_EQ(runs.layer, SushiRuntime::ExecutionLayer::Replay);
            EXPECT_EQ(runs.written, 0.0f);
        }

        TEST_F(Medium_GraphTaskSinkEveryRun, ABodyThatPromisesNothingIsCalledAtEachRun)
        {
            EXPECT_EQ(run_three_times(ExecutionMode::ForceSYCL, false).body_calls, std::size_t{3});
        }

        TEST_F(Medium_GraphTaskSinkEveryRun, AReferenceBodyIsCalledAtEachRunWhateverItPromises)
        {
            const RepeatedRuns runs = run_three_times(ExecutionMode::ForceReference, true);

            EXPECT_EQ(runs.body_calls, std::size_t{3});
            EXPECT_NE(runs.layer, SushiRuntime::ExecutionLayer::Replay);
        }

        /** @brief Returns an empty event, the kernel of the split the sink tests state. */
        sycl::event idle_part_kernel(const SushiRuntime::SplitPart&, SushiRuntime::span<const std::uint64_t>,
                                     sycl::queue&, SushiRuntime::span<const sycl::event>,
                                     SushiRuntime::BoundOperands)
        {
            return sycl::event();
        }

        /** @brief Returns a description that states a split of 4 units writing slot 0, run by idle_part_kernel. */
        [[nodiscard]] TaskDescription split_description()
        {
            auto split = std::make_shared<SushiRuntime::NodeSplit>();
            split->extent = 4;
            split->operation = SushiRuntime::OperationID(4242u);
            split->writes.push_back(SushiRuntime::OperandMap{0, {SushiRuntime::BandMap{0, 4}}});
            TaskDescription description;
            description.name = "graph.split";
            description.state_split(StatedSplit{split, &idle_part_kernel});
            return description;
        }

        /** @brief Tests that a split task recorded through a sink with a table adds its kernel to the table. */
        TEST(Medium_GraphTaskSinkSplit, ASplitTaskAddsItsKernelToTheTable)
        {
            SushiRuntime::Graph graph = TestEnvironment::runtime().graph();
            PartKernelTable part_kernels;
            GraphTaskSink sink(graph.recorder(), &part_kernels);
            RuntimeTensorSubject tensors;
            const Tensor target = sink_target_of(tensors);
            OperandSet operands;
            operands.writes(target);

            sink.add_pair(split_description(), operands, ExecutionMode::Auto, NodeStamp(), [](PairRun&)
                          {
                          });

            EXPECT_TRUE(part_kernels.has(SushiRuntime::OperationID(4242u)));
            EXPECT_EQ(part_kernels.size(), std::size_t{1});
        }

        /** @brief Returns split_description with a Fold join under operation 4343, folded by fold_kernel. */
        [[nodiscard]] TaskDescription fold_description(PartKernel fold_kernel)
        {
            TaskDescription description = split_description();
            auto split = std::make_shared<SushiRuntime::NodeSplit>(*description.split);
            split->join = SushiRuntime::SplitJoin{SushiRuntime::JoinKind::Fold, SushiRuntime::OperationID(4343u)};
            description.state_split(StatedSplit{split, &idle_part_kernel, fold_kernel});
            return description;
        }

        /** @brief Records description through a sink with part_kernels, writing one target. */
        void record_through_table(const TaskDescription& description, PartKernelTable& part_kernels)
        {
            SushiRuntime::Graph graph = TestEnvironment::runtime().graph();
            GraphTaskSink sink(graph.recorder(), &part_kernels);
            RuntimeTensorSubject tensors;
            const Tensor target = sink_target_of(tensors);
            OperandSet operands;
            operands.writes(target);

            sink.add_pair(description, operands, ExecutionMode::Auto, NodeStamp(), [](PairRun&)
                          {
                          });
        }

        /** @brief Tests that a graph sink states splits exactly when it holds a part kernel table. */
        TEST(Medium_GraphTaskSinkSplit, ASinkStatesSplitsOnlyWithATable)
        {
            SushiRuntime::Graph graph = TestEnvironment::runtime().graph();
            PartKernelTable part_kernels;
            const GraphTaskSink with_table(graph.recorder(), &part_kernels);
            const GraphTaskSink without_table(graph.recorder());

            EXPECT_TRUE(with_table.states_splits());
            EXPECT_FALSE(without_table.states_splits());
        }

        /** @brief Tests that a Fold split adds its part kernel and its fold kernel to the table. */
        TEST(Medium_GraphTaskSinkSplit, AFoldSplitAddsItsPartAndFoldKernels)
        {
            PartKernelTable part_kernels;

            record_through_table(fold_description(&idle_part_kernel), part_kernels);

            EXPECT_TRUE(part_kernels.has(SushiRuntime::OperationID(4242u)));
            EXPECT_TRUE(part_kernels.has(SushiRuntime::OperationID(4343u)));
            EXPECT_EQ(part_kernels.size(), std::size_t{2});
        }

        /** @brief Tests that a Fold split without a fold kernel is recorded whole and adds nothing. */
        TEST(Medium_GraphTaskSinkSplit, AFoldSplitWithoutAFoldKernelAddsNothing)
        {
            PartKernelTable part_kernels;

            record_through_table(fold_description(nullptr), part_kernels);

            EXPECT_EQ(part_kernels.size(), std::size_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS
