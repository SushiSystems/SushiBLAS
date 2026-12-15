/**************************************************************************/
/* runtime_node_buffer_source.cpp                                         */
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
 * @file runtime_node_buffer_source.cpp
 * @brief Defines RuntimeNodeBufferSource::allocate.
 * @author Mustafa Garip
 */

#include <SushiBLAS/engine/runtime_node_buffer_source.hpp>

#include <sycl/sycl.hpp>

#include <SushiRuntime/api/data/residency.hpp>
#include <SushiRuntime/core/strong_id.hpp>

#include <SushiBLAS/tensor/runtime_block.hpp>

namespace SushiBLAS
{
    SushiRuntime::sushi_ptr<Storage> RuntimeNodeBufferSource::allocate(std::size_t bytes)
    {
        const sycl::device device =
            runtime_->advanced().queue(SushiRuntime::DeviceIndex{0}).get_device();
        const SushiRuntime::Residency residency =
            device.has(sycl::aspect::usm_shared_allocations)
                ? SushiRuntime::Residency::Shared
                : SushiRuntime::Residency::Device;
        return make_runtime_storage(*runtime_, bytes, residency, 0);
    }
} // namespace SushiBLAS
