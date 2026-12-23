/**************************************************************************/
/* cluster_node_buffers.cpp                                               */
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
 * @file cluster_node_buffers.cpp
 * @brief Defines ClusterNodeBuffers.
 * @author Mustafa Garip
 */

#include <SushiBLAS/cluster/cluster_node_buffers.hpp>

namespace SushiBLAS
{
    ClusterNodeBuffers::ClusterNodeBuffers(NodeBufferSource& source, ClusterBinding& binding) noexcept
        : source_(source), binding_(binding)
    {

    }

    SushiRuntime::sushi_ptr<Storage> ClusterNodeBuffers::allocate(std::size_t bytes)
    {
        SushiRuntime::sushi_ptr<Storage> buffer = source_.allocate(bytes);
        binding_.share(*buffer);
        return buffer;
    }
} // namespace SushiBLAS
