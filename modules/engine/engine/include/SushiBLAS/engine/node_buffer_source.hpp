/**************************************************************************/
/* node_buffer_source.hpp                                                 */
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
 * @file node_buffer_source.hpp
 * @brief Declares NodeBufferSource, the port a recorder takes the buffers its nodes own from.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/tensor/storage.hpp>

namespace SushiBLAS
{
    /**
     * @brief Allocates buffers that a recorded node owns for its life and no pool keeps.
     *
     * RuntimeScratchSource allocates them as shared residency memory of a SushiRuntime::Runtime.
     * HostScratchSource allocates and counts host memory.
     * @see modules/engine/engine/README.md
     */
    class NodeBufferSource
    {
        public:
            NodeBufferSource(const NodeBufferSource&) = delete;
            NodeBufferSource& operator=(const NodeBufferSource&) = delete;
            NodeBufferSource(NodeBufferSource&&) = delete;
            NodeBufferSource& operator=(NodeBufferSource&&) = delete;
            virtual ~NodeBufferSource() = default;

            /**
             * @brief Allocates one buffer of at least @p bytes, valid on every device the
             *        runtime places the node on.
             * @param bytes Size requested; above zero.
             * @return A storage with a global handle; never null.
             * @throws std::runtime_error if bytes is zero or the allocation fails.
             */
            [[nodiscard]] virtual SushiRuntime::sushi_ptr<Storage> allocate(std::size_t bytes) = 0;

        protected:
            /** @brief Lets an adapter construct itself; the port is never built alone. */
            NodeBufferSource() = default;
    };
} // namespace SushiBLAS
