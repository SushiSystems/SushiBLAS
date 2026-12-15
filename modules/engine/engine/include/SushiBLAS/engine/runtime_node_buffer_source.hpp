/**************************************************************************/
/* runtime_node_buffer_source.hpp                                         */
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
 * @file runtime_node_buffer_source.hpp
 * @brief Declares RuntimeNodeBufferSource, the NodeBufferSource that allocates runtime memory.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/storage.hpp>

#include <SushiBLAS/engine/node_buffer_source.hpp>

namespace SushiBLAS
{
    /**
     * @brief Allocates every node buffer as a Residency::Shared Storage when device 0 supports
     *        shared USM, or Residency::Device otherwise.
     * @see modules/engine/engine/README.md
     */
    class SB_API RuntimeNodeBufferSource final : public NodeBufferSource
    {
        public:
            /**
             * @brief Binds the source to the runtime that allocates.
             * @param runtime Must outlive the source and every buffer it allocated.
             */
            explicit RuntimeNodeBufferSource(SushiRuntime::Runtime& runtime) noexcept
                : runtime_(&runtime)
            {

            }

            /**
             * @brief Allocates a Storage of at least @p bytes in Shared USM when device 0
             *        supports it, or Device USM otherwise, for the coherence plan to copy.
             * @throws std::runtime_error as make_runtime_storage() states.
             */
            [[nodiscard]] SushiRuntime::sushi_ptr<Storage> allocate(std::size_t bytes) override;

        private:
            /// @brief The runtime that allocates; never null.
            SushiRuntime::Runtime* runtime_;
    };
} // namespace SushiBLAS
