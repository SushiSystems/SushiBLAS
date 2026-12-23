/**************************************************************************/
/* graph_task_sink.hpp                                                    */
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
 * @file graph_task_sink.hpp
 * @brief Declares GraphTaskSink, the TaskSink, KernelSink and LateCountSink that adds each task to
 *        a SushiRuntime::Recorder.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>


#include <SushiRuntime/api/graph/recorder.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/cost/cost.hpp>

#include <SushiBLAS/engine/node_stamp.hpp>
#include <SushiBLAS/engine/task_sink.hpp>
#include <SushiBLAS/engine/kernel_sink.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/late_count_sink.hpp>
#include <SushiBLAS/engine/part_kernel_table.hpp>

namespace SushiBLAS
{
    /**
     * @brief Adds every task, one-kernel task and late-count kernel as a node of one SushiRuntime::Recorder.
     * @see modules/engine/engine/README.md
     */
    class SB_API GraphTaskSink final : public TaskSink,
                                       public KernelSink,
                                       public LateCountSink
    {
        public:
            /**
             * @brief Binds the sink to the recorder it adds nodes to and the table the parts of its
             *        split nodes run through.
             * @param recorder Must outlive the sink.
             * @param part_kernels Must outlive the sink; without one every node runs whole.
             */
            explicit GraphTaskSink(SushiRuntime::Recorder& recorder,
                                   PartKernelTable* part_kernels = nullptr) noexcept
                : recorder_(&recorder), part_kernels_(part_kernels)
            {

            }

            /** @brief Reports true: the runtime runs a task of every mode. */
            [[nodiscard]] bool admits(ExecutionMode) const noexcept override { return true; }

            /** @brief Returns true when the sink holds a part kernel table. */
            [[nodiscard]] bool states_splits() const noexcept override { return part_kernels_ != nullptr; }

            /** @brief Returns how many nodes the recorder holds. */
            [[nodiscard]] std::size_t node_count() const noexcept { return recorder_->node_count(); }

            /**
             * @brief Adds a node that runs the body on the runtime's queue, costed by the table
             *        and the operands' bytes, and keeps the operand storages until the node goes.
             *
             * A task that bound operands is recorded with their handles and reads the pointers the
             * runtime bound; one that bound none is recorded as before and stays on its home device.
             * @throws std::runtime_error with the runtime's message when the recorder refuses.
             */
            void add_pair(const TaskDescription& description, const OperandSet& operands,
                          ExecutionMode mode, const NodeStamp& stamp, PairBody body) override;

            /**
             * @brief Adds a command group that builds the body on the device the runtime picks,
             *        costed and kept as add_pair() does.
             *
             * The node is of the runtime's fixed form, so a graph of them runs on its chain or its
             * replay.
             * @throws std::runtime_error with the runtime's message when the recorder refuses.
             */
            void add_kernel(const TaskDescription& description, const OperandSet& operands,
                            const NodeStamp& stamp, KernelBody body) override;

            /**
             * @brief Adds the node record adds, under the description and the cost.
             * @throws std::runtime_error with the runtime's message when the recorder refuses.
             */
            void add_late_node(const TaskDescription& description, const Cost& cost,
                               const NodeStamp& stamp, const NodeRecord& record) override;

        private:
            /// @brief The graph recorder every task is added to; never null.
            SushiRuntime::Recorder* recorder_;

            /// @brief The table a split node's part kernel is added to; null states no split.
            PartKernelTable* part_kernels_;
    };
} // namespace SushiBLAS
