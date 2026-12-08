/**************************************************************************/
/* part_kernel.hpp                                                        */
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
 * @file part_kernel.hpp
 * @brief Declares PartKernel, the function a part of a split task runs, and the operation it is registered under.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

namespace SushiBLAS
{
    /**
     * @brief Runs one part of a split task over its range on a queue and returns the event that ends it.
     *
     * Every value it reads beside its range comes from the parameters and the bound operands, so
     * the same function runs a part on any device of any machine.
     * @see modules/engine/engine/README.md
     */
    using PartKernel = sycl::event (*)(const SushiRuntime::SplitPart& part,
                                       SushiRuntime::span<const std::uint64_t> parameters,
                                       sycl::queue& queue,
                                       SushiRuntime::span<const sycl::event> dependencies,
                                       SushiRuntime::BoundOperands operands);

    /**
     * @brief Holds a split a task states and the kernel each of its parts runs.
     * @see modules/engine/engine/README.md
     */
    struct StatedSplit
    {
        std::shared_ptr<const SushiRuntime::NodeSplit> split; /**< The axis, maps, grain, cost, operation and parameters. */
        PartKernel kernel = nullptr;                          /**< The kernel registered under split->operation. */
        PartKernel fold_kernel = nullptr;                     /**< The kernel registered under split->join.fold; null for a join of kind None. */
    };

    namespace Detail
    {
        /**
         * @brief Returns the FNV-1a hash of the name the compiler gives this instantiation.
         * @tparam Kernel The type whose static run() is a PartKernel.
         */
        template<typename Kernel>
        [[nodiscard]] std::uint32_t part_kernel_key() noexcept
        {
#if defined(_MSC_VER) && !defined(__clang__)
            static const char* const name = __FUNCSIG__;
#else
            static const char* const name = __PRETTY_FUNCTION__;
#endif
            static const std::uint32_t key = [] {
                std::size_t length = 0;
                while (name[length] != '\0')
                    ++length;
                return SushiRuntime::OperationID::hash(name, length);
            }();
            return key;
        }
    } // namespace Detail

    /**
     * @brief Returns the operation a part of operation runs under when Kernel runs it.
     *
     * Two kernels of one operation, such as two epilogues of one product, get two operations.
     * @tparam Kernel The type whose static run() is a PartKernel.
     * @see modules/engine/engine/README.md
     */
    template<typename Kernel>
    [[nodiscard]] SushiRuntime::OperationID part_operation(SushiRuntime::OperationID operation) noexcept
    {
        std::uint32_t mixed = operation.value;
        const std::uint32_t key = Detail::part_kernel_key<Kernel>();
        for (int shift = 0; shift < 32; shift += 8)
        {
            mixed ^= (key >> shift) & 0xFFu;
            mixed *= 16777619u;
        }
        return SushiRuntime::OperationID(mixed == SushiRuntime::OperationID::K_NONE ? 1u : mixed);
    }
} // namespace SushiBLAS
