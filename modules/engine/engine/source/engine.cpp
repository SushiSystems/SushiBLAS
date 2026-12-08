/**************************************************************************/
/* engine.cpp                                                             */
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
 * @file engine.cpp
 * @brief Defines the Engine constructors.
 * @author Mustafa Garip
 */

#include <SushiBLAS/engine/engine.hpp>

#include <SushiBLAS/core/logger.hpp>

#include <SushiBLAS/engine/engine_log_category.hpp>
#include <SushiBLAS/engine/host_mode_admission.hpp>
#include <SushiBLAS/engine/host_node_buffer_source.hpp>
#include <SushiBLAS/engine/host_scratch_source.hpp>
#include <SushiBLAS/engine/host_work_sharing_switch.hpp>
#include <SushiBLAS/engine/part_kernel_table.hpp>
#include <SushiBLAS/engine/profile_hooks.hpp>
#include <SushiBLAS/engine/runtime_mode_admission.hpp>
#include <SushiBLAS/engine/runtime_node_buffer_source.hpp>
#include <SushiBLAS/engine/runtime_scratch_source.hpp>

#include "runtime_work_sharing_switch.hpp"

namespace SushiBLAS
{
    Engine::Engine(SushiRuntime::Runtime& runtime, Core::Layout layout)
        : block_source_(std::make_unique<RuntimeScratchSource>(runtime)),
          node_buffers_(std::make_unique<RuntimeNodeBufferSource>(runtime)),
          admission_(std::make_unique<RuntimeModeAdmission>()), scratch_pool_(*block_source_),
          part_kernels_(std::make_shared<PartKernelTable>()),
          sharing_switch_(std::make_unique<RuntimeWorkSharingSwitch>(runtime)),
          tensor_factory_(runtime, layout)
    {
        Internal::install_profile_hooks();
        runtime.advanced().install_part_kernels(part_kernels_);
        SB_LOG_INFO(K_ENGINE_LOG_CATEGORY, "SushiBLAS Engine initialized with {} layout.",
                    layout == Core::Layout::RowMajor ? "Row-Major" : "Column-Major");
    }

    Engine::~Engine() = default;

    Engine::Engine(Host, Core::Layout layout)
        : block_source_(std::make_unique<HostScratchSource>()),
          node_buffers_(std::make_unique<HostNodeBufferSource>()),
          admission_(std::make_unique<HostModeAdmission>()), scratch_pool_(*block_source_),
          sharing_switch_(std::make_unique<HostWorkSharingSwitch>()),
          mode_(ExecutionMode::ForceReference), tensor_factory_(TensorFactory::Host{}, layout)

    {
        SB_LOG_INFO(K_ENGINE_LOG_CATEGORY, "SushiBLAS host Engine initialized with {} layout.",
                    layout == Core::Layout::RowMajor ? "Row-Major" : "Column-Major");
    }
} // namespace SushiBLAS
