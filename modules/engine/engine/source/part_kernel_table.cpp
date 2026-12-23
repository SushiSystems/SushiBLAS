/**************************************************************************/
/* part_kernel_table.cpp                                                  */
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
 * @file part_kernel_table.cpp
 * @brief Defines PartKernelTable, the kernels the parts of SushiBLAS's split tasks run through.
 * @author Mustafa Garip
 */

#include <SushiBLAS/engine/part_kernel_table.hpp>

#include <algorithm>
#include <mutex>
#include <string>

#include <SushiRuntime/core/error.hpp>

#include <SushiBLAS/core/logger.hpp>

#include <SushiBLAS/engine/engine_log_category.hpp>

namespace SushiBLAS
{
    void PartKernelTable::add(SushiRuntime::OperationID operation, PartKernel kernel)
    {
        SB_ASSERT(K_ENGINE_LOG_CATEGORY, operation.is_named() && kernel != nullptr,
                  "PartKernelTable::add takes a named operation and a kernel");
        {
            const std::shared_lock<std::shared_mutex> lock(mutex_);
            if (kernels_.find(operation.value) != kernels_.end())
                return;
        }
        const std::unique_lock<std::shared_mutex> lock(mutex_);
        kernels_.emplace(operation.value, kernel);
    }

    bool PartKernelTable::has(SushiRuntime::OperationID operation) const
    {
        const std::shared_lock<std::shared_mutex> lock(mutex_);
        return kernels_.find(operation.value) != kernels_.end();
    }

    std::size_t PartKernelTable::size() const
    {
        const std::shared_lock<std::shared_mutex> lock(mutex_);
        return kernels_.size();
    }

    std::vector<PartKernelEntry> PartKernelTable::entries() const
    {
        std::vector<PartKernelEntry> listed;
        {
            const std::shared_lock<std::shared_mutex> lock(mutex_);
            listed.reserve(kernels_.size());
            for (const auto& [operation, kernel] : kernels_)
                listed.push_back(PartKernelEntry{SushiRuntime::OperationID(operation), kernel});
        }
        std::sort(listed.begin(), listed.end(),
                  [](const PartKernelEntry& left, const PartKernelEntry& right)
                  { return left.operation.value < right.operation.value; });
        return listed;
    }

    SushiRuntime::Result<sycl::event>
    PartKernelTable::submit(SushiRuntime::OperationID operation,
                            SushiRuntime::span<const std::uint64_t> parameters,
                            const SushiRuntime::SplitPart& part, sycl::queue& queue,
                            SushiRuntime::span<const sycl::event> dependencies,
                            SushiRuntime::BoundOperands operands) const
    {
        PartKernel kernel = nullptr;
        {
            const std::shared_lock<std::shared_mutex> lock(mutex_);
            const auto found = kernels_.find(operation.value);
            if (found != kernels_.end())
                kernel = found->second;
        }
        if (kernel == nullptr)
            return SushiRuntime::make_error(SushiRuntime::Error{
                SushiRuntime::ErrorCode::InvalidArgument,
                "operation " + std::to_string(operation.value) +
                    " has no SushiBLAS part kernel; record it through a recorder built with the "
                    "engine's part kernel table."});
        return kernel(part, parameters, queue, dependencies, operands);
    }
} // namespace SushiBLAS
