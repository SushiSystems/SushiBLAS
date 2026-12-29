/**************************************************************************/
/* graph_task_sink.cpp                                                    */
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
 * @file graph_task_sink.cpp
 * @brief Defines GraphTaskSink: the node that runs a recorded body and the insertion every node
 *        goes through.
 * @author Mustafa Garip
 */

#include <SushiBLAS/engine/graph_task_sink.hpp>

#include <memory>
#include <string>
#include <vector>
#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>
#include <SushiRuntime/api/graph/bound_operands.hpp>
#include <SushiRuntime/api/graph/dispatch_device.hpp>
#include <SushiRuntime/core/placement_class.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/profile/profile.hpp>

#include <SushiBLAS/engine/node_stamp.hpp>
#include <SushiBLAS/engine/pair_run.hpp>
#include <SushiBLAS/engine/kernel_run.hpp>

#include <SushiBLAS/engine/task_cost.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/recorded_scratch.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/recording_queue.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>

namespace SushiBLAS
{
    namespace
    {
        /** @brief Holds what a node promises the runtime of the work its body submits. */
        struct WorkPromises
        {
            /** @brief Whether the body orders its work by events alone. */
            bool orders_after_dependencies = false;

            /** @brief Whether every run of the body submits the same kernels. */
            bool submits_fixed_work = false;
        };

        /** @brief Returns what a pair of @p description promises under @p mode. */
        [[nodiscard]] WorkPromises pair_promises(const TaskDescription& description,
                                                 ExecutionMode mode) noexcept
        {
            if (mode == ExecutionMode::ForceReference)
                return WorkPromises{};
            return WorkPromises{description.orders_after_dependencies,
                                description.submits_fixed_work};
        }

        /**
         * @brief Runs a recorded body on the runtime's queue with a dispatcher that holds it and the
         *        operand pointers the runtime bound for the node on its device.
         */
        class GraphPairTask
        {
            public:
                /**
                 * @brief Holds the body, the mode its dispatcher routes by and the operands'
                 *        storages.
                 * @param may_be_recorded Whether the body may meet a queue that records it.
                 */
                GraphPairTask(TaskSink::PairBody body, ExecutionMode mode,
                              Internal::StorageKeepAlive retained, bool may_be_recorded)
                    : body_(std::move(body)), mode_(mode), retained_(std::move(retained)),
                      recorded_(may_be_recorded ? std::make_shared<Detail::RecordedScratch>()
                                                : nullptr)
                {

                }

                /**
                 * @brief Runs the body on @p q and returns the event that ends its work.
                 *
                 * The pointers are empty for a node that bound no handle.
                 */
                sycl::event operator()(sycl::queue& q, const std::vector<sycl::event>& deps) const
                {
                    const KernelPairDispatcher dispatcher = dispatcher_for(q);
                    PairRun run(dispatcher, deps, SushiRuntime::bound_operands());
                    {
                        SB_ZONE_FINE("blas.task_body");
                        body_(run);
                    }
                    return run.finished();
                }

            private:
                /** @brief Returns a dispatcher over @p q that keeps the leases while q records. */
                [[nodiscard]] KernelPairDispatcher dispatcher_for(sycl::queue& q) const
                {
                    if (recorded_ == nullptr || !Device::records_commands(q))
                        return KernelPairDispatcher(mode_, q);
                    recorded_->begin_recording();
                    return KernelPairDispatcher(mode_, q, *recorded_);
                }

                /// @brief The body the operation recorded.
                TaskSink::PairBody body_;

                /// @brief The mode the dispatcher routes by.
                ExecutionMode mode_;

                /// @brief The storages that stay allocated until the task is destroyed.
                Internal::StorageKeepAlive retained_;

                /// @brief The scratch its recordings lease, shared by the task's copies; null when
                ///        no command graph may record the body.
                std::shared_ptr<Detail::RecordedScratch> recorded_;
        };

        /**
         * @brief Builds a recorded kernel's command group for the device the runtime runs it on, with
         *        the operand pointers it bound there.
         */
        class GraphKernelGroup
        {
            public:
                /** @brief Holds the body and the operand storages. */
                GraphKernelGroup(KernelSink::KernelBody body, Internal::StorageKeepAlive retained)
                    : body_(std::move(body)), retained_(std::move(retained))
                {

                }

                /**
                 * @brief Launches the body's kernel in @p h.
                 * @throws std::runtime_error when the runtime names no device.
                 */
                void operator()(sycl::handler& h) const
                {
                    const sycl::device* const device = SushiRuntime::dispatch_device();
                    SB_THROW_IF(device == nullptr,
                                "a recorded kernel was built with no device: only the runtime's "
                                "dispatch builds one.");
                    KernelRun run(h, Device::profile_for(*device), SushiRuntime::bound_operands());
                    body_(run);
                }

            private:
                /// @brief The body the operation recorded.
                KernelSink::KernelBody body_;

                /// @brief The storages that stay allocated until the node is destroyed.
                Internal::StorageKeepAlive retained_;
        };

        /**
         * @brief Returns the split of description once its part kernel, and for a Fold join its
         *        fold kernel, are in part_kernels, or null when the task states none, names no
         *        kernel, folds with no fold kernel or the sink holds no table.
         */
        [[nodiscard]] std::shared_ptr<const SushiRuntime::NodeSplit>
        registered_split(const TaskDescription& description, PartKernelTable* part_kernels)
        {
            if (description.split == nullptr || description.part_kernel == nullptr ||
                part_kernels == nullptr)
                return nullptr;
            const bool folds = description.split->join.kind == SushiRuntime::JoinKind::Fold;
            if (folds && description.fold_kernel == nullptr)
                return nullptr;
            part_kernels->add(description.split->operation, description.part_kernel);
            if (folds)
                part_kernels->add(description.split->join.fold, description.fold_kernel);
            return description.split;
        }

        /**
         * @brief Adds the node record adds to recorder under the options of the description.
         * @param split The split the node states, or null for none.
         * @throws std::runtime_error with the runtime's message when the recorder refuses.
         */
        void insert_node(SushiRuntime::Recorder& recorder, const TaskDescription& description,
                         std::shared_ptr<const SushiRuntime::NodeSplit> split, const Cost& cost,
                         const NodeStamp& stamp, const WorkPromises& promises,
                         const LateCountSink::NodeRecord& record)
        {
            static_assert(TaskDescription::K_MAX_PARAMETERS <=
                              SushiRuntime::NodeOptions::K_MAX_PARAMETERS,
                          "A task description carries more parameters than a runtime node "
                          "takes.");
            SushiRuntime::NodeOptions options;
            options.name = description.name;
            options.operation = description.operation;
            options.determinism = description.determinism;
            options.orders_after_dependencies = promises.orders_after_dependencies;
            options.submits_fixed_work = promises.submits_fixed_work;
            options.parameters = SushiRuntime::span<const std::uint64_t>(
                description.parameters, TaskDescription::K_MAX_PARAMETERS);
            options.cost = Internal::node_cost_of(cost, description.shape);
            options.split = std::move(split);
            options.origin = stamp.origin;
            if (stamp.placement)
            {
                const std::string& label = stamp.placement->label.name();
                options.placement_class = SushiRuntime::PlacementClass(label.data(), label.size());
                options.placement_key = stamp.placement->key;
            }

            // The count before and the recording are one step under the recorder's mutex.
            const std::size_t recorded_before = recorder.node_count();
            record(recorder, options);
            if (recorder.node_count() == recorded_before)
            {
                const SushiRuntime::Error* refusal = recorder.refusal();
                SB_THROW_IF(true, "{}: the runtime refused the recording: {}",
                            description.name,
                            refusal != nullptr ? refusal->message.c_str() : "no reason kept");
            }
        }
    } // namespace

    void GraphTaskSink::add_pair(const TaskDescription& description, const OperandSet& operands,
                                 ExecutionMode mode, const NodeStamp& stamp, PairBody body)
    {
        // A part runs the SYCL kernel, so a task the host reference must run states no split.
        PartKernelTable* const part_kernels =
            mode == ExecutionMode::ForceReference ? nullptr : part_kernels_;
        const WorkPromises promises = pair_promises(description, mode);
        insert_node(*recorder_, description, registered_split(description, part_kernels),
                    Internal::task_cost(description.operation, description.shape, operands),
                    stamp, promises,
                    [&](SushiRuntime::Recorder& recorder, const SushiRuntime::NodeOptions& options)
                    {
                        // A node that binds no handle is recorded host-fixed: the runtime does not rebind it.
                        recorder.task(Internal::task_access(operands), operands.bound_handles(),
                                      GraphPairTask(std::move(body), mode, operands.retained(),
                                                    promises.submits_fixed_work),
                                      options);
                    });
    }

    void GraphTaskSink::add_kernel(const TaskDescription& description, const OperandSet& operands,
                                   const NodeStamp& stamp, KernelBody body)
    {
        insert_node(*recorder_, description, registered_split(description, part_kernels_),
                    Internal::task_cost(description.operation, description.shape, operands),
                    stamp, WorkPromises{description.orders_after_dependencies, false},
                    [&](SushiRuntime::Recorder& recorder, const SushiRuntime::NodeOptions& options)
                    {
                        recorder.raw_kernel(Internal::task_access(operands), operands.bound_handles(),
                                            GraphKernelGroup(std::move(body), operands.retained()),
                                            options);
                    });
    }

    void GraphTaskSink::add_late_node(const TaskDescription& description, const Cost& cost,
                                      const NodeStamp& stamp, const NodeRecord& record)
    {
        insert_node(*recorder_, description, registered_split(description, part_kernels_), cost,
                    stamp, WorkPromises{description.orders_after_dependencies, false}, record);
    }
} // namespace SushiBLAS
