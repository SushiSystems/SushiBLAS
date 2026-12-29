/**************************************************************************/
/* scratch_shelf.hpp                                                      */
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
 * @file scratch_shelf.hpp
 * @brief Declares the shelf of idle device scratch blocks and the block it lends.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <mutex>
#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <exception>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/core/logger.hpp>

#include <SushiBLAS/engine/profile_hooks.hpp>
#include <SushiBLAS/engine/engine_log_category.hpp>
#include <SushiBLAS/engine/scratch_block.hpp>
#include <SushiBLAS/engine/scratch_block_return.hpp>
#include <SushiBLAS/engine/scratch_large_idle.hpp>
#include <SushiBLAS/engine/scratch_event_state.hpp>
#include <SushiBLAS/engine/sycl_work_watcher.hpp>
#include <SushiBLAS/engine/scratch_work_watcher.hpp>
#include <SushiBLAS/engine/scratch_pending_returns.hpp>
#include <SushiBLAS/engine/scratch_block_source.hpp>
#include <SushiBLAS/engine/scratch_lease_counters.hpp>
#include <SushiBLAS/engine/scratch_recorded_hold.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /** @brief Holds the smallest pooled block size in bytes. */
        inline constexpr std::size_t K_SCRATCH_MIN_BLOCK_BYTES = 128;

        /** @brief Holds the largest block size of a size class in bytes. */
        inline constexpr std::size_t K_SCRATCH_MAX_BLOCK_BYTES = 4096;

        /** @brief Holds how many idle blocks one size class of one device keeps. */
        inline constexpr std::size_t K_SCRATCH_IDLE_BLOCKS_PER_CLASS = 64;

        /**
         * @brief Returns the size class whose blocks hold bytes, or K_SCRATCH_UNPOOLED above them.
         */
        [[nodiscard]] inline constexpr std::size_t scratch_class_of(std::size_t bytes) noexcept
        {
            std::size_t index = 0;
            std::size_t capacity = K_SCRATCH_MIN_BLOCK_BYTES;
            while (capacity < bytes && index < K_SCRATCH_CLASS_COUNT)
            {
                capacity *= 2;
                ++index;
            }
            return index;
        }

        /** @brief Returns the block size of a pooled size class, in bytes. */
        [[nodiscard]] inline constexpr std::size_t
        scratch_class_bytes(std::size_t size_class) noexcept
        {
            return K_SCRATCH_MIN_BLOCK_BYTES << size_class;
        }

        static_assert(scratch_class_of(1) == 0 && scratch_class_of(129) == 1,
                      "A request is rounded up to the smallest class that holds it.");
        static_assert(scratch_class_bytes(K_SCRATCH_CLASS_COUNT - 1) == K_SCRATCH_MAX_BLOCK_BYTES &&
                      scratch_class_of(K_SCRATCH_MAX_BLOCK_BYTES + 1) == K_SCRATCH_UNPOOLED,
                      "The class table ends at K_SCRATCH_MAX_BLOCK_BYTES.");

        /**
         * @brief Keeps the idle scratch blocks of one block source, per device: by size class,
         *        and above the classes under a ceiling of bytes.
         * @see modules/engine/engine/README.md
         */
        class ScratchShelf final : public ScratchBlockReturn
        {
            public:
                /**
                 * @brief Reserves the idle lists over a block source, so returning a block never
                 *        allocates.
                 * @param source Serves every block; must outlive the shelf or its close().
                 * @param watcher Reads and waits on the work on returned blocks.
                 */
                explicit ScratchShelf(ScratchBlockSource& source,
                                      std::shared_ptr<const ScratchWorkWatcher> watcher =
                                          std::make_shared<const SyclWorkWatcher>())
                    : source_(&source), idle_(source.device_count()),
                      large_(source.device_count()), recorded_(source.device_count()),
                      pending_(std::move(watcher))
                {
                    reserve_idle_lists();
                }

                ScratchShelf(const ScratchShelf&) = delete;
                ScratchShelf& operator=(const ScratchShelf&) = delete;
                ScratchShelf(ScratchShelf&&) = delete;
                ScratchShelf& operator=(ScratchShelf&&) = delete;

                /** @brief Waits on the work of every pending block, then frees every block. */
                ~ScratchShelf() override
                {
                    close();
                }

                /**
                 * @brief Lends a block of at least bytes: an idle one whose work ended or went
                 *        to the same in-order @p queue, or a new one whose fold counter is zero.
                 * @pre bytes is above zero.
                 * @return A block with no handle on it and no shelf set; the caller owns it.
                 * @throws std::runtime_error if the shelf is closed, device_index is out of range
                 *         or the allocation fails.
                 */
                [[nodiscard]] ScratchBlock* take(std::size_t bytes, std::size_t device_index,
                                                 const sycl::queue* queue = nullptr)
                {
                    ScratchBlock* taken = nullptr;
                    Internal::in_scratch_zone(Internal::ScratchZone::Lease, [&]
                    {
                        taken = lease_block(bytes, device_index, in_order(queue));
                    });
                    return taken;
                }

                /**
                 * @brief Lends a block of at least bytes to the recordings of a task's body and
                 *        counts bytes under K_SCRATCH_RECORDED_BYTES until the block comes back.
                 * @pre bytes is above zero.
                 * @return A block as take() returns it.
                 * @throws std::runtime_error as take() states, and when bytes pass the ceiling.
                 */
                [[nodiscard]] ScratchBlock* take_recorded(std::size_t bytes,
                                                          std::size_t device_index)
                {
                    count_recorded(bytes, device_index);
                    try
                    {
                        ScratchBlock* const block = take(bytes, device_index);
                        block->recorded_bytes = bytes;
                        return block;
                    }
                    catch (...)
                    {
                        uncount_recorded(bytes, device_index);
                        throw;
                    }
                }

                /**
                 * @brief Takes back a block whose fold counter is zero: keeps it idle, or frees it
                 *        when its class, the ceiling of bytes or a closed shelf leaves no room.
                 * @pre block came from take() of this shelf, has no handle on it and no shelf set.
                 */
                void give_back(ScratchBlock* block) noexcept
                {
                    std::unique_ptr<ScratchBlock> owned(block);
                    const std::lock_guard<std::mutex> lock(guard_);
                    keep_idle(std::move(owned));
                }

                /**
                 * @brief Adds @p events to the work on a lent block, under the shelf's mutex; a
                 *        block lent to recordings notes none, since a recorded event has no state.
                 * @pre block is lent from this shelf.
                 * @throws std::bad_alloc when the list cannot grow; the events already added stay.
                 */
                void note_work(ScratchBlock* block, const std::vector<sycl::event>& events) override
                {
                    const std::lock_guard<std::mutex> lock(guard_);
                    if (block->recorded_bytes != 0)
                        return;
                    block->returned_after.insert(block->returned_after.end(), events.begin(),
                                                 events.end());
                }

                /**
                 * @brief Takes back a block whose last handle was dropped, after its noted work.
                 *
                 * After a failure or a recording it waits on that work and the block's queue and
                 * re-zeroes the fold counter cell; else a block still at work stays pending.
                 * @param failed Whether the holder dropped it while an exception was in flight.
                 * @pre block came from take() of this shelf, has no handle on it and no shelf set.
                 */
                void give_back_lent(ScratchBlock* block, bool failed) noexcept override
                {
                    Internal::in_scratch_zone(Internal::ScratchZone::Return,
                                              [&] { return_lent(block, failed); });
                }

                /**
                 * @brief Moves every pending block whose work has ended to the idle blocks; a
                 *        block whose work failed is recovered first, outside the shelf's mutex.
                 */
                void reclaim_completed()
                {
                    Internal::in_scratch_zone(Internal::ScratchZone::Reclaim,
                                              [&] { reclaim_ended(); });
                }

                /** @brief Returns how many returned blocks wait for the work that uses them. */
                [[nodiscard]] std::size_t pending_block_count() const
                {
                    return pending_.count();
                }

                /**
                 * @brief Returns the index of the device queue @p queue, as the source counts it.
                 * @throws std::runtime_error when the shelf is closed or no such queue is driven.
                 */
                [[nodiscard]] std::size_t device_index_of(const sycl::queue& queue) const
                {
                    return open_source().device_index_of(queue);
                }

                /** @brief Returns how many leases an idle block answered. */
                [[nodiscard]] std::uint64_t pool_hits() const noexcept { return counters_.hits(); }

                /** @brief Returns how many pooled leases found their class empty and allocated. */
                [[nodiscard]] std::uint64_t pool_misses() const noexcept
                {
                    return counters_.misses();
                }

                /** @brief Returns how many leases above the classes allocated. */
                [[nodiscard]] std::uint64_t unpooled_leases() const noexcept
                {
                    return counters_.unpooled();
                }

                /** @brief Returns how many blocks sit idle across every device and class. */
                [[nodiscard]] std::size_t idle_block_count() const
                {
                    const std::lock_guard<std::mutex> lock(guard_);
                    std::size_t count = 0;
                    for (const auto& classes : idle_)
                    {
                        for (const auto& idle : classes)
                            count += idle.size();
                    }
                    for (const ScratchLargeIdle& large : large_)
                        count += large.count();
                    return count;
                }

                /**
                 * @brief Frees every idle block whose work ended and holds the rest pending; lent
                 *        blocks are not touched.
                 */
                void trim()
                {
                    reclaim_completed();
                    std::vector<std::unique_ptr<ScratchBlock>> released;
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        release_idle_into(released);
                    }
                    hold_running(released);
                }

                /**
                 * @brief Waits on the work of every pending block, frees every block it holds
                 *        and lets go of the source; a block lent now is freed when it comes back.
                 *
                 * Idempotent. After it, take() and device_index_of() throw.
                 */
                void close() noexcept
                {
                    std::vector<std::unique_ptr<ScratchBlock>> released;
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        source_ = nullptr;
                        release_idle_into(released);
                    }
                    hold_running(released);
                    pending_.drain();
                }

                /** @brief Reports whether close() ran. */
                [[nodiscard]] bool is_closed() const
                {
                    const std::lock_guard<std::mutex> lock(guard_);
                    return source_ == nullptr;
                }

            private:
                /// @brief The idle lists of one device, one per size class.
                using ClassLists =
                    std::array<std::vector<std::unique_ptr<ScratchBlock>>, K_SCRATCH_CLASS_COUNT>;

                /// @brief The source that serves every block; null once the shelf is closed.
                ScratchBlockSource* source_;

                /// @brief Serialises every read and write of source_, idle_, large_, recorded_ and
                ///        the work noted on a lent block; no wait runs under it.
                mutable std::mutex guard_;

                /// @brief The idle blocks, indexed by device queue and then by size class.
                std::vector<ClassLists> idle_;

                /// @brief The idle blocks above the size classes, indexed by device queue.
                std::vector<ScratchLargeIdle> large_;

                /// @brief The bytes lent to recordings, indexed by device queue.
                std::vector<ScratchRecordedHold> recorded_;

                /// @brief The returned blocks whose work may still run.
                ScratchPendingReturns pending_;

                /// @brief The counts of how leases were answered.
                ScratchLeaseCounters counters_;

                /**
                 * @brief Returns the source of an open shelf.
                 * @throws std::runtime_error when the shelf is closed.
                 */
                [[nodiscard]] ScratchBlockSource& open_source() const
                {
                    ScratchBlockSource* source = nullptr;
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        source = source_;
                    }
                    SB_THROW_IF(source == nullptr,
                                "The scratch pool is gone; its shelf lends no more blocks.");
                    return *source;
                }

                /**
                 * @brief Keeps a block idle, or frees it when its class, the ceiling of bytes above
                 *        the classes or a closed shelf leaves no room; a null block is ignored.
                 * @pre guard_ is held.
                 */
                void keep_idle(std::unique_ptr<ScratchBlock> owned) noexcept
                {
                    if (owned == nullptr || source_ == nullptr)
                        return;
                    if (owned->device_index >= idle_.size())
                        return;

                    if (owned->size_class == K_SCRATCH_UNPOOLED)
                    {
                        owned = large_[owned->device_index].keep(std::move(owned));
                        return;
                    }

                    auto& idle = idle_[owned->device_index][owned->size_class];

                    // The list was reserved to its ceiling, so this push_back cannot allocate.
                    if (idle.size() < K_SCRATCH_IDLE_BLOCKS_PER_CLASS)
                        idle.push_back(std::move(owned));
                }

                /**
                 * @brief Moves every idle block into @p released.
                 * @pre guard_ is held.
                 */
                void release_idle_into(std::vector<std::unique_ptr<ScratchBlock>>& released)
                {
                    for (auto& classes : idle_)
                    {
                        for (auto& idle : classes)
                        {
                            for (auto& block : idle)
                                released.push_back(std::move(block));
                            idle.clear();
                        }
                    }
                    for (ScratchLargeIdle& large : large_)
                        large.release_into(released);
                }

                /**
                 * @brief Counts @p bytes for the recordings of one device.
                 * @throws std::runtime_error when the source drives no such device or its
                 *         recordings would pass K_SCRATCH_RECORDED_BYTES.
                 */
                void count_recorded(std::size_t bytes, std::size_t device_index)
                {
                    const std::lock_guard<std::mutex> lock(guard_);
                    SB_THROW_IF(device_index >= recorded_.size(),
                                "The scratch pool drives no device {}.", device_index);
                    ScratchRecordedHold& hold = recorded_[device_index];
                    SB_THROW_IF(
                        !hold.add(bytes),
                        "The recordings of device {} keep {} bytes of scratch; {} more pass "
                        "their ceiling of {}.",
                        device_index, hold.bytes(), bytes, K_SCRATCH_RECORDED_BYTES);
                }

                /**
                 * @brief Counts @p bytes less for the recordings of one device.
                 * @pre count_recorded() counted them.
                 */
                void uncount_recorded(std::size_t bytes, std::size_t device_index) noexcept
                {
                    const std::lock_guard<std::mutex> lock(guard_);
                    recorded_[device_index].remove(bytes);
                }

                /// @brief Reserves every idle list to its ceiling.
                void reserve_idle_lists()
                {
                    for (auto& classes : idle_)
                    {
                        for (auto& idle : classes)
                            idle.reserve(K_SCRATCH_IDLE_BLOCKS_PER_CLASS);
                    }
                }

                /// @brief Returns @p queue when it runs its work in order, and nothing otherwise.
                [[nodiscard]] static std::optional<sycl::queue> in_order(const sycl::queue* queue)
                {
                    if (queue == nullptr || !queue->is_in_order())
                        return std::nullopt;
                    return *queue;
                }

                /**
                 * @brief Keeps a block whose work went to an in-order queue idle with that work,
                 *        asking no event, while its class list has room.
                 * @return False when the block stays with the caller.
                 */
                [[nodiscard]] bool keep_ordered(std::unique_ptr<ScratchBlock>& owned,
                                                std::vector<sycl::event>& work) noexcept
                {
                    if (!owned->ordered_queue || owned->size_class == K_SCRATCH_UNPOOLED)
                        return false;
                    const std::lock_guard<std::mutex> lock(guard_);
                    if (source_ == nullptr || owned->device_index >= idle_.size())
                        return false;
                    auto& idle = idle_[owned->device_index][owned->size_class];
                    if (idle.size() >= K_SCRATCH_IDLE_BLOCKS_PER_CLASS)
                        return false;
                    owned->returned_after.swap(work);
                    // The list was reserved to its ceiling, so this push_back cannot allocate.
                    idle.push_back(std::move(owned));
                    return true;
                }

                /**
                 * @brief Holds each released block whose work may still run pending, or waits on
                 *        it when the pending list cannot grow; the rest are freed by the caller.
                 */
                void hold_running(std::vector<std::unique_ptr<ScratchBlock>>& released) noexcept
                {
                    for (std::unique_ptr<ScratchBlock>& block : released)
                    {
                        if (block == nullptr || block->returned_after.empty())
                            continue;
                        std::vector<sycl::event> work;
                        work.swap(block->returned_after);
                        block->ordered_queue.reset();
                        if (pending_.state_of(work) == ScratchWorkState::Complete)
                            continue;
                        if (!pending_.hold(block, work))
                            pending_.recover(block, work);
                    }
                }

                /// @brief Holds give_back_lent's work, run inside its zone.
                void return_lent(ScratchBlock* block, bool failed) noexcept
                {
                    std::unique_ptr<ScratchBlock> owned(block);
                    std::vector<sycl::event> work;
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        work.swap(owned->returned_after);
                    }
                    const std::size_t recorded =
                        std::exchange(owned->recorded_bytes, std::size_t{0});
                    if (recorded != 0)
                        uncount_recorded(recorded, owned->device_index);

                    // A recording's block notes no work, so its counter cell counts as unknown.
                    const bool is_unknown = failed || recorded != 0;
                    if (!is_unknown && keep_ordered(owned, work))
                        return;
                    owned->ordered_queue.reset();
                    const ScratchWorkState state =
                        is_unknown ? ScratchWorkState::Failed : pending_.state_of(work);
                    if (state == ScratchWorkState::Running && !is_closed() &&
                        pending_.hold(owned, work))
                        return;

                    if (state != ScratchWorkState::Complete)
                        pending_.recover(owned, work);
                    give_back(owned.release());
                }

                /// @brief Holds reclaim_completed's work, run inside its zone.
                void reclaim_ended()
                {
                    std::vector<std::unique_ptr<ScratchBlock>> ended = pending_.take_ended();
                    const std::lock_guard<std::mutex> lock(guard_);
                    for (std::unique_ptr<ScratchBlock>& block : ended)
                        keep_idle(std::move(block));
                }

                /**
                 * @brief Hands out an idle block that holds bytes and its fold counter cell, or
                 *        allocates one; take times it.
                 * @param ordered The in-order queue the lease's work goes to, if it has one.
                 */
                [[nodiscard]] ScratchBlock* lease_block(std::size_t bytes, std::size_t device_index,
                                                        const std::optional<sycl::queue>& ordered)
                {
                    const std::size_t needed = scratch_bytes_with_counter(bytes);
                    const std::size_t size_class = scratch_class_of(needed);
                    ScratchBlockSource& source = open_source();

                    if (ScratchBlock* idle = take_idle(needed, size_class, device_index, ordered))
                        return idle;
                    reclaim_completed();
                    settle_ordered(size_class, device_index);
                    if (ScratchBlock* idle = take_idle(needed, size_class, device_index, ordered))
                        return idle;

                    counters_.count(size_class == K_SCRATCH_UNPOOLED
                                        ? Internal::ScratchLeaseKind::Unpooled
                                        : Internal::ScratchLeaseKind::PoolMiss);

                    const std::size_t capacity = size_class == K_SCRATCH_UNPOOLED
                                                     ? needed
                                                     : scratch_class_bytes(size_class);

                    auto block = std::make_unique<ScratchBlock>();
                    block->storage = source.serve(capacity, device_index);
                    block->device_index = device_index;
                    block->size_class = size_class;
                    block->capacity = capacity;
                    block->ordered_queue = ordered;

                    const std::uint32_t zero = 0;
                    block->storage->copy_from_host(&zero, capacity - K_FOLD_COUNTER_BYTES,
                                                   K_FOLD_COUNTER_BYTES);
                    return block.release();
                }

                /**
                 * @brief Hands out an idle block that fits, or null: one whose work ended, or one
                 *        whose work went to the same in-order queue, which then starts it first.
                 */
                [[nodiscard]] ScratchBlock* take_idle(std::size_t needed, std::size_t size_class,
                                                      std::size_t device_index,
                                                      const std::optional<sycl::queue>& ordered)
                {
                    if (device_index >= idle_.size())
                        return nullptr;

                    const std::lock_guard<std::mutex> lock(guard_);
                    std::unique_ptr<ScratchBlock> idle;
                    if (size_class == K_SCRATCH_UNPOOLED)
                        idle = large_[device_index].take(needed);
                    else
                        idle = take_serving(idle_[device_index][size_class], ordered);

                    if (idle == nullptr)
                        return nullptr;
                    idle->returned_after.clear();
                    idle->ordered_queue = ordered;
                    counters_.count(Internal::ScratchLeaseKind::PoolHit);
                    return idle.release();
                }

                /**
                 * @brief Takes the newest block of @p idle whose work ended or went to @p ordered.
                 * @pre guard_ is held.
                 */
                [[nodiscard]] static std::unique_ptr<ScratchBlock>
                take_serving(std::vector<std::unique_ptr<ScratchBlock>>& idle,
                             const std::optional<sycl::queue>& ordered)
                {
                    for (std::size_t at = idle.size(); at-- > 0;)
                    {
                        const ScratchBlock& block = *idle[at];
                        const bool ended = block.returned_after.empty();
                        if (!ended && !(ordered && block.ordered_queue == ordered))
                            continue;
                        std::unique_ptr<ScratchBlock> taken = std::move(idle[at]);
                        idle.erase(idle.begin() + static_cast<std::ptrdiff_t>(at));
                        return taken;
                    }
                    return nullptr;
                }

                /**
                 * @brief Asks the work on each idle block of one class whose work went to an
                 *        in-order queue, and marks the blocks whose work ended free for any lease.
                 */
                void settle_ordered(std::size_t size_class, std::size_t device_index)
                {
                    if (size_class == K_SCRATCH_UNPOOLED || device_index >= idle_.size())
                        return;
                    std::vector<std::pair<const ScratchBlock*, sycl::event>> ended;
                    std::vector<std::pair<const ScratchBlock*, std::vector<sycl::event>>> asked;
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        for (const std::unique_ptr<ScratchBlock>& block :
                             idle_[device_index][size_class])
                        {
                            if (!block->returned_after.empty())
                                asked.emplace_back(block.get(), block->returned_after);
                        }
                    }
                    for (const auto& [block, work] : asked)
                    {
                        if (pending_.state_of(work) == ScratchWorkState::Complete)
                            ended.emplace_back(block, work.front());
                    }
                    const std::lock_guard<std::mutex> lock(guard_);
                    for (std::unique_ptr<ScratchBlock>& block : idle_[device_index][size_class])
                    {
                        for (const auto& [asked_block, first] : ended)
                        {
                            // A block lent and returned since the query holds other work.
                            if (block.get() == asked_block && !block->returned_after.empty() &&
                                block->returned_after.front() == first)
                                block->returned_after.clear();
                        }
                    }
                }
        };
    } // namespace Detail
} // namespace SushiBLAS
