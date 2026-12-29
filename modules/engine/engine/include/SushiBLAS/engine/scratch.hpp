/**************************************************************************/
/* scratch.hpp                                                            */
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
 * @file scratch.hpp
 * @brief Declares ScratchBuffer, the lease on one pooled device scratch block.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <exception>

#include <sycl/sycl.hpp>
#include <SushiRuntime/region/buffer_region.hpp>

#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/tensor/storage.hpp>

#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>

namespace SushiBLAS
{
    /**
     * @class ScratchBuffer
     * @brief Leases one device scratch block; the block returns to its pool when the last copy dies.
     * @see modules/engine/engine/README.md
     */
    class ScratchBuffer final
    {
        public:
            /** @brief Builds an empty handle that leases nothing. */
            ScratchBuffer() noexcept = default;

            /**
             * @brief Leases at least bytes of device memory from pool, or nothing when bytes is zero.
             * @param device_index Device queue that owns the block: the operand's
             *        Storage::device_index().
             * @throws std::runtime_error if the allocation of a new block fails.
             */
            ScratchBuffer(ScratchPool& pool, std::size_t bytes, std::size_t device_index)
                : ScratchBuffer(pool.shelf(), bytes, device_index)
            {

            }

            /**
             * @brief Leases at least bytes of device memory from a shelf, or nothing when bytes is zero.
             * @param device_index Device queue that owns the block.
             * @param queue The queue the lease's work goes to, or null when it is not known.
             * @throws std::runtime_error if the allocation of a new block fails.
             */
            ScratchBuffer(const SushiRuntime::sushi_ptr<Detail::ScratchShelf>& shelf,
                          std::size_t bytes, std::size_t device_index,
                          const sycl::queue* queue = nullptr)
                : bytes_(bytes)
            {
                if (bytes_ != 0)
                    hold(shelf, shelf->take(bytes_, device_index, queue));
            }

            /**
             * @brief Leases at least bytes of device memory for the recordings of a task's body, or
             *        nothing when bytes is zero.
             * @throws std::runtime_error as ScratchShelf::take_recorded() states.
             */
            [[nodiscard]] static ScratchBuffer
            for_recording(const SushiRuntime::sushi_ptr<Detail::ScratchShelf>& shelf,
                          std::size_t bytes, std::size_t device_index)
            {
                ScratchBuffer lease;
                if (bytes == 0)
                    return lease;
                lease.hold(shelf, shelf->take_recorded(bytes, device_index));
                lease.bytes_ = bytes;
                return lease;
            }

            /** @brief Puts one more handle on other's block. */
            ScratchBuffer(const ScratchBuffer& other) noexcept
                : block_(other.block_), bytes_(other.bytes_)
            {
                if (block_ != nullptr)
                    block_->handles.fetch_add(1, std::memory_order_relaxed);
            }

            /** @brief Takes other's handle and leaves other empty. */
            ScratchBuffer(ScratchBuffer&& other) noexcept
                : block_(std::exchange(other.block_, nullptr)),
                  bytes_(std::exchange(other.bytes_, std::size_t{0}))
            {

            }

            /** @brief Releases this handle and puts one more on other's block. */
            ScratchBuffer& operator=(const ScratchBuffer& other) noexcept
            {
                ScratchBuffer copy(other);
                swap(copy);
                return *this;
            }

            /** @brief Releases this handle and takes other's. */
            ScratchBuffer& operator=(ScratchBuffer&& other) noexcept
            {
                ScratchBuffer moved(std::move(other));
                swap(moved);
                return *this;
            }

            /**
             * @brief Releases this handle; the last one returns the block to its shelf once the
             *        work noted through return_after() ends.
             *
             * A last handle dropped while an exception is in flight returns the block only after
             * the noted work and the block's queue are waited on and its fold counter is re-zeroed.
             */
            ~ScratchBuffer()
            {
                if (block_ == nullptr)
                    return;

                if (block_->handles.fetch_sub(1, std::memory_order_acq_rel) != 1)
                    return;

                // The shelf pointer leaves the block first, so an idle block never owns its shelf.
                const SushiRuntime::sushi_ptr<Detail::ScratchBlockReturn> shelf = std::move(block_->shelf);
                shelf->give_back_lent(block_, std::uncaught_exceptions() > 0);
            }

            /**
             * @brief Notes @p done on the shared block's work list, which the shelf keeps behind
             *        its mutex; the handle itself is unchanged, so the method is const.
             *
             * The block is lent again only after every noted event completes. Any copy may call
             * it from any thread.
             * @throws std::bad_alloc when the list of work cannot grow.
             */
            void return_after(const sycl::event& done) const
            {
                return_after(std::vector<sycl::event>{done});
            }

            /** @brief Notes every event in @p work on the shared block's work list; see above. */
            void return_after(const std::vector<sycl::event>& work) const
            {
                if (block_ != nullptr)
                    block_->shelf->note_work(block_, work);
            }

            /**
             * @brief Returns the fold counter cell of the leased block: one std::uint32_t on the
             *        lease's device, valid for the lease's life, zero when the lease is handed out.
             * @return Null when the handle leases nothing.
             * @see modules/engine/engine/README.md
             */
            [[nodiscard]] std::uint32_t* fold_counter() const noexcept
            {
                return block_ != nullptr ? block_->fold_counter() : nullptr;
            }

            /** @brief Returns the base address, or null when the handle leases nothing. */
            [[nodiscard]] void* data() const noexcept
            {
                return block_ != nullptr ? block_->storage->allocation_base() : nullptr;
            }

            /** @brief Returns the usable size in bytes: what the caller asked for, 0 when empty. */
            [[nodiscard]] std::size_t bytes() const noexcept { return bytes_; }

            /** @brief Returns true when the handle leases no block. */
            [[nodiscard]] bool is_empty() const noexcept { return bytes_ == 0; }

            /**
             * @brief Returns the region a task that writes the scratch declares, named by the
             *        handle of the leased block's storage.
             * @return An empty region when the handle leases nothing.
             */
            [[nodiscard]] SushiRuntime::BufferRegion region() const noexcept
            {
                if (block_ == nullptr)
                    return {};
                return {block_->storage->global_handle(), 0, bytes_};
            }

            /**
             * @brief Returns the allocation behind the leased block, or null when the handle
             *        leases nothing.
             */
            [[nodiscard]] SushiRuntime::sushi_ptr<Storage> storage() const noexcept
            {
                return block_ != nullptr ? block_->storage : SushiRuntime::sushi_ptr<Storage>();
            }

        private:
            /** @brief Puts the first handle on @p block, which @p shelf lent. */
            void hold(const SushiRuntime::sushi_ptr<Detail::ScratchShelf>& shelf,
                      Detail::ScratchBlock* block) noexcept
            {
                block_ = block;
                block_->shelf = shelf;
                block_->handles.store(1, std::memory_order_relaxed);
            }

            /** @brief Exchanges the handles of two buffers. */
            void swap(ScratchBuffer& other) noexcept
            {
                std::swap(block_, other.block_);
                std::swap(bytes_, other.bytes_);
            }

            /// @brief The leased block, or null when bytes_ is zero.
            Detail::ScratchBlock* block_ = nullptr;

            /// @brief The size the caller asked for, in bytes.
            std::size_t bytes_ = 0;
    };

    /** @brief Names the lease a task body holds on one device scratch block. */
    using ScratchLease = ScratchBuffer;
} // namespace SushiBLAS
