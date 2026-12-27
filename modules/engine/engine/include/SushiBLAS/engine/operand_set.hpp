/**************************************************************************/
/* operand_set.hpp                                                        */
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
 * @file operand_set.hpp
 * @brief Declares OperandSet, the tensors one task reads and writes, and the storage it retains.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <algorithm>

#include <SushiRuntime/api/data/residency.hpp>
#include <SushiRuntime/handle/global_handle.hpp>
#include <SushiRuntime/region/buffer_region.hpp>
#include <SushiRuntime/region/liveness.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/tensor/storage_block.hpp>

#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>

namespace SushiBLAS
{
    namespace Internal
    {
        /**
         * @brief Holds one reference to each distinct Storage a recorded task must keep allocated.
         * @see modules/engine/engine/README.md
         */
        class StorageKeepAlive final
        {
            public:
                /** @brief Holds how many storages fit before the list spills to the heap. */
                static constexpr std::size_t K_INLINE_CAPACITY = 6;

                /**
                 * @brief Takes a reference to storage unless it is null or already held.
                 * @return Whether storage is newly held.
                 */
                bool retain(const SushiRuntime::sushi_ptr<Storage>& storage)
                {
                    if (storage == nullptr || holds(storage.get()))
                        return false;

                    if (count_ < K_INLINE_CAPACITY)
                        inline_[count_] = storage;
                    else
                        overflow_.push_back(storage);
                    ++count_;
                    return true;
                }

                /** @brief Takes a reference to every storage other holds. */
                void retain_all(const StorageKeepAlive& other)
                {
                    const std::size_t inline_count = std::min(other.count_, K_INLINE_CAPACITY);
                    for (std::size_t i = 0; i < inline_count; ++i)
                        retain(other.inline_[i]);
                    for (const SushiRuntime::sushi_ptr<Storage>& held : other.overflow_)
                        retain(held);
                }

                /** @brief Returns how many distinct storages are held. */
                [[nodiscard]] std::size_t size() const noexcept { return count_; }

            private:
                /** @brief Reports whether storage is already held. */
                [[nodiscard]] bool holds(const Storage* storage) const noexcept
                {
                    const std::size_t inline_count = std::min(count_, K_INLINE_CAPACITY);
                    for (std::size_t i = 0; i < inline_count; ++i)
                    {
                        if (inline_[i].get() == storage)
                            return true;
                    }
                    for (const SushiRuntime::sushi_ptr<Storage>& held : overflow_)
                    {
                        if (held.get() == storage)
                            return true;
                    }
                    return false;
                }

                /// @brief The first K_INLINE_CAPACITY storages, in the order they were retained.
                std::array<SushiRuntime::sushi_ptr<Storage>, K_INLINE_CAPACITY> inline_{};

                /// @brief The storages past the inline capacity.
                std::vector<SushiRuntime::sushi_ptr<Storage>> overflow_;

                /// @brief How many storages inline_ and overflow_ hold together.
                std::size_t count_ = 0;
        };
    } // namespace Internal

    /**
     * @brief Collects the tensors one task touches: their regions and the storage they live in.
     * @see modules/engine/engine/README.md
     */
    class OperandSet final
    {
        public:
            /** @brief Declares that the task reads operand; a tensor without storage adds nothing. */
            OperandSet& reads(const Tensor& operand)
            {
                if (!operand.storage)
                    return *this;

                append(reads_, operand.region());
                retain(operand);
                return *this;
            }

            /**
             * @brief Declares that the task reads only this many elements of operand.
             *
             * The whole region orders the task; the elements are what its cost counts.
             */
            OperandSet& reads(const Tensor& operand, std::int64_t elements)
            {
                untouched_read_bytes_ += untouched_bytes(operand, elements);
                return reads(operand);
            }

            /** @brief Declares that the task writes only this many elements of operand. */
            OperandSet& writes(const Tensor& operand, std::int64_t elements)
            {
                untouched_written_bytes_ += untouched_bytes(operand, elements);
                return writes(operand);
            }

            /** @brief Declares that the task updates only this many elements of operand. */
            OperandSet& updates(const Tensor& operand, std::int64_t elements)
            {
                return reads(operand, elements).writes(operand, elements);
            }

            /** @brief Declares that the task writes operand; a tensor without storage adds nothing. */
            OperandSet& writes(const Tensor& operand)
            {
                if (!operand.storage)
                    return *this;

                append(writes_, operand.region());
                retain(operand);
                return *this;
            }

            /** @brief Declares that the task reads and writes operand in place. */
            OperandSet& updates(const Tensor& operand)
            {
                return reads(operand).writes(operand);
            }

            /**
             * @brief Binds the allocation of operand to the task, which is then recorded by handle.
             *
             * A task binds every tensor its body dereferences, in a fixed order. It declares no
             * region, and merge() copies no binding.
             * @return The slot and offset of the first element; a tensor without storage binds
             *         nothing and its binding reads as a null address.
             */
            [[nodiscard]] OperandBinding bind(const Tensor& operand)
            {
                if (!operand.storage)
                    return OperandBinding();

                const OperandBinding binding{
                    bound_handles_.size(),
                    static_cast<std::size_t>(operand.storage_offset) *
                        Core::bytes_per_element(operand.dtype)};
                bound_handles_.push_back(operand.global_handle());
                bound_bases_.push_back(operand.storage->allocation_base());
                return binding;
            }

            /** @brief Declares that the task writes a device scratch; an empty one adds nothing. */
            OperandSet& scratch(const ScratchBuffer& buffer)
            {
                if (buffer.is_empty())
                    return *this;

                append(writes_, buffer.region());
                retained_.retain(buffer.storage());
                return *this;
            }

            /**
             * @brief Declares that the task writes the whole of a buffer it owns, keeps the buffer
             *        alive with the task and binds it by handle, so a part and a fold read its
             *        address on their own device.
             * @return The slot of the buffer, at offset 0; a null storage binds nothing.
             */
            [[nodiscard]] OperandBinding bind_owned(const SushiRuntime::sushi_ptr<Storage>& storage)
            {
                if (!storage)
                    return OperandBinding();

                append(writes_, SushiRuntime::BufferRegion{storage->global_handle(), 0,
                                                           storage->size_bytes()});
                retained_.retain(storage);
                const OperandBinding binding{bound_handles_.size(), 0};
                bound_handles_.push_back(storage->global_handle());
                bound_bases_.push_back(storage->allocation_base());
                return binding;
            }

            /** @brief Adds every declaration of other to this set. */
            OperandSet& merge(const OperandSet& other)
            {
                for (const SushiRuntime::BufferRegion& region : other.reads_)
                    append(reads_, region);
                for (const SushiRuntime::BufferRegion& region : other.writes_)
                    append(writes_, region);
                retained_.retain_all(other.retained_);
                untouched_read_bytes_ += other.untouched_read_bytes_;
                untouched_written_bytes_ += other.untouched_written_bytes_;
                owners_.insert(owners_.end(), other.owners_.begin(), other.owners_.end());
                has_device_only_operand_ = has_device_only_operand_ || other.has_device_only_operand_;
                return *this;
            }

            /** @brief Returns the byte intervals the task reads, in declaration order. */
            [[nodiscard]] const std::vector<SushiRuntime::BufferRegion>&
            read_regions() const noexcept
            {
                return reads_;
            }

            /** @brief Returns the byte intervals the task writes, in declaration order. */
            [[nodiscard]] const std::vector<SushiRuntime::BufferRegion>&
            write_regions() const noexcept
            {
                return writes_;
            }

            /**
             * @brief Returns the bytes the declared regions span, an updated region counted twice.
             *
             * A K_WHOLE region adds nothing. A lower bound of the traffic for dense operands; for
             * a strided view the span of the view, with no guaranteed direction.
             * @see modules/foundation/cost/README.md
             */
            [[nodiscard]] std::uint64_t declared_bytes() const noexcept
            {
                return declared_read_bytes() + declared_written_bytes();
            }

            /**
             * @brief Returns the sum of the lengths of the read regions; a region with no length of its own counts nothing.
             * @see modules/foundation/cost/README.md
             */
            [[nodiscard]] std::uint64_t declared_read_bytes() const noexcept
            {
                return span_of(reads_);
            }

            /**
             * @brief Returns the sum of the lengths of the written regions; a region with no length of its own counts nothing.
             * @see modules/foundation/cost/README.md
             */
            [[nodiscard]] std::uint64_t declared_written_bytes() const noexcept
            {
                return span_of(writes_);
            }

            /** @brief Returns the declared read bytes without those the task leaves alone. */
            [[nodiscard]] std::uint64_t touched_read_bytes() const noexcept
            {
                return declared_read_bytes() - untouched_read_bytes_;
            }

            /** @brief Returns the declared written bytes without those the task leaves alone. */
            [[nodiscard]] std::uint64_t touched_written_bytes() const noexcept
            {
                return declared_written_bytes() - untouched_written_bytes_;
            }

            /** @brief Returns the storages the recorded task holds a reference to. */
            [[nodiscard]] const Internal::StorageKeepAlive& retained() const noexcept
            {
                return retained_;
            }

            /**
             * @brief Returns the observers of the owners of borrowed storage the task names.
             * @return Empty when every declared tensor lives in storage this library allocated.
             */
            [[nodiscard]] const std::vector<SushiRuntime::LivenessObserver>&
            owner_liveness() const noexcept
            {
                return owners_;
            }

            /** @brief Returns the handle of each bound allocation, in bind order. */
            [[nodiscard]] const std::vector<SushiRuntime::GlobalHandle>&
            bound_handles() const noexcept
            {
                return bound_handles_;
            }

            /**
             * @brief Returns the base address of each bound allocation, in bind order.
             *
             * A planned allocation has no host address and reports null; the graph sink never reads
             * the list, a host sink refuses a null base.
             */
            [[nodiscard]] const std::vector<void*>& bound_bases() const noexcept
            {
                return bound_bases_;
            }

            /** @brief Reports whether a declared tensor lives in device-only USM. */
            [[nodiscard]] bool has_device_only_operand() const noexcept
            {
                return has_device_only_operand_;
            }

        private:
            /** @brief Holds the region count reserved on the first declaration. */
            static constexpr std::size_t K_TYPICAL_REGIONS = 4;

            /** @brief Returns the length of region; a K_WHOLE region states none and gives 0. */
            [[nodiscard]] static std::uint64_t
            stated_length(const SushiRuntime::BufferRegion& region) noexcept
            {
                return region.length == SushiRuntime::BufferRegion::K_WHOLE ? 0U : region.length;
            }

            /** @brief Returns the bytes of operand's region past those of this many elements. */
            [[nodiscard]] static std::uint64_t untouched_bytes(const Tensor& operand,
                                                               std::int64_t elements)
            {
                if (!operand.storage)
                    return 0;
                const std::uint64_t length = stated_length(operand.region());
                const std::uint64_t touched =
                    elements < 1 ? 0U
                                 : static_cast<std::uint64_t>(elements) *
                                       Core::bytes_per_element(operand.dtype);
                return length > touched ? length - touched : 0U;
            }

            /** @brief Returns the sum of the lengths of regions; a K_WHOLE region adds nothing. */
            [[nodiscard]] static std::uint64_t
            span_of(const std::vector<SushiRuntime::BufferRegion>& regions) noexcept
            {
                std::uint64_t total = 0;
                for (const SushiRuntime::BufferRegion& region : regions)
                    total += stated_length(region);
                return total;
            }

            /** @brief Appends region, reserving K_TYPICAL_REGIONS on the first call. */
            static void append(std::vector<SushiRuntime::BufferRegion>& regions,
                               const SushiRuntime::BufferRegion& region)
            {
                if (regions.empty())
                    regions.reserve(K_TYPICAL_REGIONS);
                regions.push_back(region);
            }

            /**
             * @brief Retains the storage of operand and notes a device-only residency.
             * @pre operand has storage.
             */
            void retain(const Tensor& operand)
            {
                if (retained_.retain(operand.storage))
                {
                    SushiRuntime::LivenessObserver owner = operand.storage->owner_liveness();
                    if (names_an_owner(owner))
                        owners_.push_back(std::move(owner));
                }
                if (operand.storage->residency() == SushiRuntime::Residency::Device)
                    has_device_only_operand_ = true;
            }

            /// @brief The regions declared through reads() and updates().
            std::vector<SushiRuntime::BufferRegion> reads_;

            /// @brief The regions declared through writes(), updates() and scratch().
            std::vector<SushiRuntime::BufferRegion> writes_;

            /// @brief One reference per distinct storage behind the declared regions.
            Internal::StorageKeepAlive retained_;

            /// @brief The owner observer of each distinct borrowed storage behind the regions.
            std::vector<SushiRuntime::LivenessObserver> owners_;

            /// @brief The handle of each allocation bind() took, in bind order.
            std::vector<SushiRuntime::GlobalHandle> bound_handles_;

            /// @brief The base address of each allocation bind() took, in bind order.
            std::vector<void*> bound_bases_;

            /// @brief The bytes of the read regions the task leaves untouched.
            std::uint64_t untouched_read_bytes_ = 0;

            /// @brief The bytes of the written regions the task leaves untouched.
            std::uint64_t untouched_written_bytes_ = 0;

            /// @brief Whether a declared tensor is Residency::Device.
            bool has_device_only_operand_ = false;
    };
} // namespace SushiBLAS
