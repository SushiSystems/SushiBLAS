/**************************************************************************/
/* task_description.hpp                                                   */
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
 * @file task_description.hpp
 * @brief Declares TaskDescription, what an operation states about the task it records.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <type_traits>

#include <SushiRuntime/core/determinism.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>

#include <SushiBLAS/engine/engine_log_category.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>

namespace SushiBLAS
{
    /**
     * @brief Holds the name, the operation, the determinism, the scalar parameters and the cost shape of one recorded task.
     * @see modules/engine/engine/README.md
     */
    struct TaskDescription
    {
        /** @brief Holds how many parameter slots a task carries. */
        static constexpr std::size_t K_MAX_PARAMETERS = 8;

        /** @brief The label the task reports under; must outlive the record call. */
        const char* name = "unnamed_task";

        /** @brief The operation the task performs; a default id names none. */
        SushiRuntime::OperationID operation = SushiRuntime::OperationID();

        /** @brief The determinism contract the task states; the runtime carries it and reports it. */
        SushiRuntime::Determinism determinism = SushiRuntime::Determinism::Unstated;

        /** @brief The parameter slots; a slot never written holds 0. */
        std::uint64_t parameters[K_MAX_PARAMETERS] = {0};

        /**
         * @brief The shape facts the cost rule of the operation reads; empty states none, and the
         *        task then states no cost.
         * @see modules/foundation/cost/README.md
         */
        CostShape shape;

        /**
         * @brief How the runtime may cut the task into parts; null states none and the task runs whole.
         * @see modules/engine/engine/README.md
         */
        std::shared_ptr<const SushiRuntime::NodeSplit> split;

        /**
         * @brief The kernel a part of split runs, registered under split->operation; a sink
         *        without a part kernel table drops the split and the task runs whole.
         * @see modules/engine/engine/README.md
         */
        PartKernel part_kernel = nullptr;

        /**
         * @brief The kernel the fold of split runs, registered under split->join.fold; null for
         *        a join of kind None.
         * @see modules/engine/engine/README.md
         */
        PartKernel fold_kernel = nullptr;

        /**
         * @brief Whether the task orders its device work through SYCL event dependencies alone and
         *        reads no operand data on the host; cleared automatically under ForceReference.
         * @see modules/engine/engine/README.md
         */
        bool orders_after_dependencies = true;

        /**
         * @brief Whether every run of the body submits the same kernels, waits for nothing and
         *        touches no operand on the host, so a command graph may record it; cleared
         *        automatically under ForceReference.
         * @see modules/engine/engine/README.md
         */
        bool submits_fixed_work = false;

        /** @brief States stated's split, the kernel its parts run and the kernel its fold runs. */
        void state_split(const StatedSplit& stated)
        {
            split = stated.split;
            part_kernel = stated.kernel;
            fold_kernel = stated.fold_kernel;
        }

        /**
         * @brief Writes the bytes of value to one slot.
         * @tparam T Trivially copyable and at most 64 bits wide.
         * @pre 0 <= index < K_MAX_PARAMETERS; a release build ignores an index outside it.
         */
        template<typename T>
        void set_parameter(int index, T value) noexcept
        {
            static_assert(std::is_trivially_copyable_v<T>, "A parameter is copied byte by byte.");
            static_assert(sizeof(T) <= sizeof(std::uint64_t), "A parameter fits in one slot.");
            SB_ASSERT(K_ENGINE_LOG_CATEGORY, index >= 0 && index < static_cast<int>(K_MAX_PARAMETERS),
                      "A task parameter was written outside the slots of TaskDescription");
            if (index >= 0 && index < static_cast<int>(K_MAX_PARAMETERS))
                std::memcpy(&parameters[index], &value, sizeof(T));
        }

        /**
         * @brief Returns the bytes of one slot read as T.
         * @tparam T Trivially copyable and at most 64 bits wide.
         * @pre 0 <= index < K_MAX_PARAMETERS; a release build returns T{} for an index outside it.
         */
        template<typename T>
        [[nodiscard]] T parameter(int index) const noexcept
        {
            static_assert(std::is_trivially_copyable_v<T>, "A parameter is copied byte by byte.");
            static_assert(sizeof(T) <= sizeof(std::uint64_t), "A parameter fits in one slot.");
            SB_ASSERT(K_ENGINE_LOG_CATEGORY, index >= 0 && index < static_cast<int>(K_MAX_PARAMETERS),
                      "A task parameter was read outside the slots of TaskDescription");
            T value{};
            if (index >= 0 && index < static_cast<int>(K_MAX_PARAMETERS))
                std::memcpy(&value, &parameters[index], sizeof(T));
            return value;
        }
    };
} // namespace SushiBLAS
