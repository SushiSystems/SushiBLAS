/**************************************************************************/
/* worker_part_kernels.hpp                                                */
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
 * @file worker_part_kernels.hpp
 * @brief Declares register_part_kernels(), which gives a worker the kernels of an engine's split tasks.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiRuntime/distributed/kernel_registry.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/engine/part_kernel_table.hpp>

namespace SushiBLAS
{
    /**
     * @brief Registers every kernel of a table as a part kernel of a worker's registry.
     *
     * A worker records the master's operations once on an engine of its own, runs none of them and
     * passes that engine's part_kernels() here.
     * @pre kernels is not sealed: no WorkerAgent or run_worker() has been given it.
     * @see modules/engine/cluster/README.md
     */
    SB_API void register_part_kernels(const PartKernelTable& table,
                                      SushiRuntime::Distributed::KernelRegistry& kernels);
} // namespace SushiBLAS
