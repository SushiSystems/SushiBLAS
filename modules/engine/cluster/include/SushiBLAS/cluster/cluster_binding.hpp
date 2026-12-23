/**************************************************************************/
/* cluster_binding.hpp                                                    */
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
 * @file cluster_binding.hpp
 * @brief Declares ClusterBinding, the cluster and the kernel registry one engine works with.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiRuntime/distributed/cluster.hpp>
#include <SushiRuntime/distributed/kernel_registry.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiBLAS/cluster/tensor_pack.hpp>

namespace SushiBLAS
{
    /**
     * @brief Shares packs and tensors with a cluster and hands the packs' tasks the kernel registry.
     *
     * It exposes what this module's bricks and their callers use, never the whole Cluster.
     * @see modules/engine/cluster/README.md
     */
    class SB_API ClusterBinding final
    {
        public:
            /**
             * @brief Binds a cluster and the registry its tasks' kernels come from.
             * @pre kernels is not null.
             */
            ClusterBinding(
                SushiRuntime::Distributed::Cluster cluster,
                SushiRuntime::sushi_ptr<SushiRuntime::Distributed::KernelRegistry> kernels);

            /**
             * @brief Refuses a null kernel registry; the constructor calls it, and it needs no
             *        runtime or cluster.
             * @throws std::runtime_error when kernels is null.
             */
            static void require_kernels(
                const SushiRuntime::sushi_ptr<SushiRuntime::Distributed::KernelRegistry>& kernels);

            /**
             * @brief Shares a pack's buffer with the workers until the buffer is released.
             *
             * The buffer leaves the cluster's registry when the last copy of the pack is
             * destroyed, through the allocator's release observer.
             */
            void share(const TensorPack& pack);

            /**
             * @brief Shares a whole allocation with the workers until its last owner releases it.
             * @pre The allocation is of the runtime the cluster is attached to, and no graph that
             *      touches it has run yet.
             * @throws std::runtime_error when no device owns the allocation: memory outside a
             *         runtime, and Residency::Planned.
             */
            void share(const Storage& storage);

            /**
             * @brief Shares the allocation a tensor lies in, so parts of an operation over it may
             *        run on a worker.
             * @pre As for share(const Storage&).
             * @throws std::runtime_error when the tensor has no storage or its storage is refused.
             * @see modules/engine/cluster/README.md
             */
            void share(const Tensor& tensor);

            /** @brief Returns whether a pack's buffer is shared with the workers. */
            [[nodiscard]] bool is_shared(const TensorPack& pack) const;

            /** @brief Returns whether the allocation a tensor lies in is shared with the workers. */
            [[nodiscard]] bool is_shared(const Tensor& tensor) const;

            /** @brief Returns whether a live worker advertises an operation. */
            [[nodiscard]] bool has_worker_for(SushiRuntime::OperationID operation) const;

            /** @brief Returns the registry the tasks' kernels come from. */
            [[nodiscard]] const SushiRuntime::Distributed::KernelRegistry& kernels() const noexcept
            {
                return *kernels_;
            }

        private:
            /// @brief The handle of the master the buffers are shared with.
            SushiRuntime::Distributed::Cluster cluster_;

            /// @brief The registry record_remote() reads the kernels from; never null.
            SushiRuntime::sushi_ptr<SushiRuntime::Distributed::KernelRegistry> kernels_;
    };
} // namespace SushiBLAS
