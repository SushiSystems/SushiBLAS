/**************************************************************************/
/* cluster_node_buffers.hpp                                               */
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
 * @file cluster_node_buffers.hpp
 * @brief Declares ClusterNodeBuffers, a node buffer source whose buffers the workers of a cluster know.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/engine/node_buffer_source.hpp>
#include <SushiBLAS/tensor/storage.hpp>

#include <SushiBLAS/cluster/cluster_binding.hpp>

namespace SushiBLAS
{
    /**
     * @brief Allocates a node's buffers through another source and shares each with a cluster.
     *
     * A recorder built with it states folds whose parts may run on a worker: a part writes its
     * results into a buffer the node owns, which no caller can share.
     * @see modules/engine/cluster/README.md
     */
    class SB_API ClusterNodeBuffers final : public NodeBufferSource
    {
        public:
            /**
             * @brief Builds a source over the one that allocates and the binding that shares.
             * @param source Allocates each buffer, as Engine::node_buffers() does; must outlive this object.
             * @param binding Shares each buffer; must outlive this object.
             */
            ClusterNodeBuffers(NodeBufferSource& source, ClusterBinding& binding) noexcept;

            /**
             * @brief Allocates one buffer of at least @p bytes and shares it with the workers.
             * @throws std::runtime_error when the source fails or the binding refuses the buffer.
             */
            [[nodiscard]] SushiRuntime::sushi_ptr<Storage> allocate(std::size_t bytes) override;

        private:
            /// @brief Allocates the buffers.
            NodeBufferSource& source_;

            /// @brief Shares the buffers.
            ClusterBinding& binding_;
    };
} // namespace SushiBLAS
