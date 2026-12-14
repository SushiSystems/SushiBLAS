/**************************************************************************/
/* tensor_pack.hpp                                                        */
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
 * @file tensor_pack.hpp
 * @brief Declares TensorPack, a flat pinned host buffer that gathers a list of tensors.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/handle/global_handle.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>
#include <SushiRuntime/distributed/buffer_view.hpp>

#include <SushiBLAS/core/export.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiBLAS/cluster/pack_layout.hpp>

namespace SushiBLAS
{
    /**
     * @brief Owns the buffer of one pack layout and records the copies into and out of it.
     *
     * The buffer is pinned host memory (Residency::Host) of the device its owner names, so
     * Cluster::share() accepts it.
     * Copies of a pack name the same buffer.
     * @see modules/engine/cluster/README.md
     */
    class SB_API TensorPack final
    {
        public:
            /**
             * @brief Allocates the buffer of a layout as pinned host memory of one device.
             * @param device_index The device the packed tensors live on; a device of runtime.
             * @throws std::runtime_error when runtime drives no such device.
             */
            TensorPack(SushiRuntime::Runtime& runtime, PackLayout layout, std::size_t device_index);

            /** @brief Returns where each tensor lies in the buffer. */
            [[nodiscard]] const PackLayout& layout() const noexcept { return layout_; }

            /** @brief Returns the layout's fingerprint. */
            [[nodiscard]] std::uint64_t fingerprint() const noexcept
            {
                return layout_.fingerprint();
            }

            /** @brief Returns the buffer's address. */
            [[nodiscard]] void* data() const noexcept { return storage_->allocation_base(); }

            /** @brief Returns the handle the cluster shares the buffer by. */
            [[nodiscard]] SushiRuntime::GlobalHandle global_handle() const noexcept
            {
                return storage_->global_handle();
            }

            /** @brief Returns the device the buffer was allocated on. */
            [[nodiscard]] std::size_t device_index() const
            {
                return storage_->require_device_index("TensorPack::device_index");
            }

            /** @brief Returns the bytes of the layout, which the buffer holds at least. */
            [[nodiscard]] std::size_t size_bytes() const noexcept { return layout_.size_bytes(); }

            /** @brief Returns the view a registered task names the buffer by. */
            [[nodiscard]] SushiRuntime::Distributed::BufferView view() const noexcept
            {
                return SushiRuntime::Distributed::BufferView{data(), size_bytes()};
            }

            /**
             * @brief Returns a tensor over the place of one entry; no byte is copied.
             *
             * The view has the entry's type, layout and shape and holds the pack's storage, so
             * it stays valid after the pack is gone.
             * @param index The position of the entry in the layout.
             * @throws std::out_of_range when index is not below the layout's entry count.
             */
            [[nodiscard]] Tensor tensor(std::size_t index) const;

            /**
             * @brief Returns a one-dimensional tensor over the whole segment of a data type.
             *
             * It holds every entry of that type, one after the other, and holds the pack's
             * storage. A type no entry has gives an empty tensor.
             */
            [[nodiscard]] Tensor segment_tensor(Core::DataType dtype) const;

            /**
             * @brief Records one task that copies each tensor into its place in the buffer.
             * @param sources One contiguous tensor per entry, in the layout's order.
             * @throws std::runtime_error when a tensor does not match its entry or lives on
             *         another device than the pack.
             */
            TaskHandle record_gather(TaskRecorder& recorder,
                                     SushiRuntime::span<const Tensor> sources) const;

            /**
             * @brief Records one task that copies each place of the buffer into its tensor.
             * @param targets One contiguous tensor per entry, in the layout's order.
             * @throws std::runtime_error when a tensor does not match its entry or lives on
             *         another device than the pack.
             */
            TaskHandle record_scatter(TaskRecorder& recorder,
                                      SushiRuntime::span<const Tensor> targets) const;

        private:
            /** @brief Returns a Float32 tensor over the whole buffer, the pack as an operand. */
            [[nodiscard]] Tensor as_operand() const;

            /// @brief Where each tensor lies.
            PackLayout layout_;

            /// @brief The pinned host memory the tensors are packed into.
            SushiRuntime::sushi_ptr<Storage> storage_;
    };
} // namespace SushiBLAS
