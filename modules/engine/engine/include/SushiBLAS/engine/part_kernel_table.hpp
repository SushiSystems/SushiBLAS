/**************************************************************************/
/* part_kernel_table.hpp                                                  */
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
 * @file part_kernel_table.hpp
 * @brief Declares PartKernelTable, the kernels the parts of SushiBLAS's split tasks run through, and its entries.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <shared_mutex>
#include <unordered_map>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/result.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/part_kernels.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>

namespace SushiBLAS
{
    /** @brief Holds the operation a split names and the kernel that runs its parts. */
    struct PartKernelEntry
    {
        SushiRuntime::OperationID operation; /**< What the split's operation, or its join's fold, holds. */
        PartKernel kernel = nullptr;         /**< The kernel added first under operation. */
    };

    /**
     * @brief Holds one PartKernel per operation and runs a part through it; safe from several
     *        threads, lookups shared and adds exclusive.
     * @see modules/engine/engine/README.md
     */
    class SB_API PartKernelTable final : public SushiRuntime::PartKernels
    {
        public:
            PartKernelTable() = default;
            PartKernelTable(const PartKernelTable&) = delete;
            PartKernelTable& operator=(const PartKernelTable&) = delete;
            PartKernelTable(PartKernelTable&&) = delete;
            PartKernelTable& operator=(PartKernelTable&&) = delete;
            ~PartKernelTable() override = default;

            /**
             * @brief Adds kernel under operation unless the operation has one already.
             * @pre operation names one, and kernel is not null.
             */
            void add(SushiRuntime::OperationID operation, PartKernel kernel);

            /** @brief Returns whether operation has a kernel. */
            [[nodiscard]] bool has(SushiRuntime::OperationID operation) const;

            /** @brief Returns how many operations have a kernel. */
            [[nodiscard]] std::size_t size() const;

            /** @brief Returns a copy of every entry, by rising operation value. */
            [[nodiscard]] std::vector<PartKernelEntry> entries() const;

            /**
             * @brief Runs the part through the kernel of operation.
             * @return The part's event, or InvalidArgument when operation has no kernel.
             */
            [[nodiscard]] SushiRuntime::Result<sycl::event>
            submit(SushiRuntime::OperationID operation,
                   SushiRuntime::span<const std::uint64_t> parameters,
                   const SushiRuntime::SplitPart& part, sycl::queue& queue,
                   SushiRuntime::span<const sycl::event> dependencies,
                   SushiRuntime::BoundOperands operands) const override;

        private:
            /// @brief Guards kernels_: shared by lookups, exclusive for an add.
            mutable std::shared_mutex mutex_;

            /// @brief The kernel of each operation, keyed by its value.
            std::unordered_map<std::uint32_t, PartKernel> kernels_;
    };
} // namespace SushiBLAS
