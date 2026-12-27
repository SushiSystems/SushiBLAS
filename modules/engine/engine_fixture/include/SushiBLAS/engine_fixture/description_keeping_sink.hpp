/**************************************************************************/
/* description_keeping_sink.hpp                                           */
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
 * @file description_keeping_sink.hpp
 * @brief Declares DescriptionKeepingSink, a task sink that keeps what each task was recorded with and runs nothing.
 * @author Mustafa Garip
 * @see modules/engine/engine_fixture/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiBLAS/cost/cost.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_cost.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_sink.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @class DescriptionKeepingSink
         * @brief Keeps the description, the declared written bytes and the bound operand count of
         *        each task, and runs nothing.
         */
        class DescriptionKeepingSink final : public TaskSink
        {
            public:
                /** @brief Builds a sink that states splits as told. */
                explicit DescriptionKeepingSink(bool splits) noexcept : splits_(splits)
                {

                }

                /** @brief Admits every mode. */
                [[nodiscard]] bool admits(ExecutionMode) const noexcept override { return true; }

                /** @brief Returns what the sink was built with. */
                [[nodiscard]] bool states_splits() const noexcept override { return splits_; }

                /** @brief Keeps the description, the cost, the bytes written and the operands. */
                void add_pair(const TaskDescription& description, const OperandSet& operands,
                              ExecutionMode, const NodeStamp&, PairBody) override
                {
                    descriptions.push_back(description);
                    costs.push_back(
                        Internal::task_cost(description.operation, description.shape, operands));
                    written_bytes.push_back(operands.declared_written_bytes());
                    bound_counts.push_back(operands.bound_handles().size());
                }

                /// @brief The description of each task, in recording order.
                std::vector<TaskDescription> descriptions;

                /// @brief The cost each task states.
                std::vector<Cost> costs;

                /// @brief The bytes each task declared it writes.
                std::vector<std::uint64_t> written_bytes;

                /// @brief The operands each task bound.
                std::vector<std::size_t> bound_counts;

            private:
                /// @brief Whether the sink states splits.
                bool splits_;
        };
    } // namespace Test
} // namespace SushiBLAS
