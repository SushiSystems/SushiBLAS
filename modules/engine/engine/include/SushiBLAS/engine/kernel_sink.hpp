/**************************************************************************/
/* kernel_sink.hpp                                                        */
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


/**
 * @file kernel_sink.hpp
 * @brief Declares KernelSink, the port a TaskRecorder adds a one-kernel task through.
 * @author Mustafa Garip
 */

#pragma once

#include <functional>

namespace SushiBLAS
{
    class KernelRun;
    class OperandSet;
    struct NodeStamp;
    struct TaskDescription;

    /**
     * @brief Receives a task that is one device kernel launched the same way at every run.
     *
     * Such a task is a command group of the runtime's graph, which a replay records. It has no host
     * form, so only a sink over a SushiRuntime graph takes one. A TaskRecorder holds this port
     * beside its TaskSink, or none; GraphTaskSink is its adapter.
     * @see modules/engine/engine/README.md
     */
    class KernelSink
    {
        public:
            /// @brief Launches exactly one kernel in the command group of the run it is given.
            using KernelBody = std::function<void(KernelRun&)>;

            KernelSink(const KernelSink&) = delete;
            KernelSink& operator=(const KernelSink&) = delete;
            KernelSink(KernelSink&&) = delete;
            KernelSink& operator=(KernelSink&&) = delete;
            virtual ~KernelSink() = default;

            /**
             * @brief Adds one task whose command group body builds, and keeps the operand storages
             *        until the task goes.
             * @param body Reads each operand's address from its run, never from its closure.
             * @throws std::runtime_error with the runtime's message when the recorder refuses.
             */
            virtual void add_kernel(const TaskDescription& description, const OperandSet& operands,
                                    const NodeStamp& stamp, KernelBody body) = 0;

        protected:
            /** @brief Lets an adapter construct itself; the port is never built alone. */
            KernelSink() = default;
    };
} // namespace SushiBLAS
