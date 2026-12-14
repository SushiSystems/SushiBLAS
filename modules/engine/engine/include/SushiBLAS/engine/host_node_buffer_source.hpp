/**************************************************************************/
/* host_node_buffer_source.hpp                                            */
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
 * @file host_node_buffer_source.hpp
 * @brief Declares HostNodeBufferSource, the NodeBufferSource that allocates host memory no runtime owns.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/storage.hpp>

#include <SushiBLAS/engine/node_buffer_source.hpp>

namespace SushiBLAS
{
    /**
     * @brief Allocates every node buffer as a host Storage, so a host engine needs no runtime.
     * @see modules/engine/engine/README.md
     */
    class SB_API HostNodeBufferSource final : public NodeBufferSource
    {
        public:
            /**
             * @brief Allocates a host Storage of at least @p bytes.
             * @throws std::runtime_error if bytes is zero.
             * @throws std::bad_alloc if the allocation fails.
             */
            [[nodiscard]] SushiRuntime::sushi_ptr<Storage> allocate(std::size_t bytes) override;
    };
} // namespace SushiBLAS
