/**************************************************************************/
/* scratch_pending_returns.hpp                                            */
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
 * @file scratch_pending_returns.hpp
 * @brief Declares ScratchPendingReturns, the returned scratch blocks that wait for their work.
 * @author Mustafa Garip
 */

#pragma once

#include <mutex>
#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <exception>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/engine_log_category.hpp>
#include <SushiBLAS/engine/scratch_block.hpp>
#include <SushiBLAS/engine/scratch_event_state.hpp>
#include <SushiBLAS/engine/scratch_work_watcher.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /**
         * @brief Holds returned blocks until their work ends, recovers a block whose work failed,
         *        and drains every block at close.
         *
         * No wait runs under its mutex.
         * @see modules/engine/engine/README.md
         */
        class ScratchPendingReturns final
        {
            public:
                /**
                 * @brief Reads and waits on work through @p watcher.
                 * @throws std::runtime_error when watcher is null.
                 */
                explicit ScratchPendingReturns(std::shared_ptr<const ScratchWorkWatcher> watcher)
                    : watcher_(std::move(watcher))
                {
                    SB_THROW_IF(watcher_ == nullptr, "Pending scratch returns need a watcher.");
                }

                /** @brief Returns the state of @p work. */
                [[nodiscard]] ScratchWorkState state_of(const std::vector<sycl::event>& work) const
                {
                    return scratch_work_state(work, *watcher_);
                }

                /**
                 * @brief Keeps a block until its work ends.
                 * @return False when the list cannot hold it; the caller keeps block and work.
                 */
                [[nodiscard]] bool hold(std::unique_ptr<ScratchBlock>& block,
                                        std::vector<sycl::event>& work) noexcept
                {
                    try
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        pending_.emplace_back(std::move(work), std::move(block));
                        return true;
                    }
                    catch (const std::exception& error)
                    {
                        SB_LOG_WARN(K_ENGINE_LOG_CATEGORY,
                                    "A returned scratch block could not wait pending ({}); the "
                                    "return waits on its work.", error.what());
                    }
                    return false;
                }

                /**
                 * @brief Takes out every block whose work ended, recovering outside the mutex each
                 *        whose work failed; a block that cannot be recovered is freed.
                 * @return The blocks ready to be lent again, their counter cells zero.
                 */
                [[nodiscard]] std::vector<std::unique_ptr<ScratchBlock>> take_ended()
                {
                    std::vector<std::unique_ptr<ScratchBlock>> ended;
                    std::vector<PendingBlock> failed;
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        std::size_t waiting = 0;
                        for (PendingBlock& pending : pending_)
                        {
                            const ScratchWorkState state = state_of(pending.first);
                            if (state == ScratchWorkState::Running)
                                std::swap(pending_[waiting++], pending);
                            else if (state == ScratchWorkState::Failed)
                                failed.push_back(std::move(pending));
                            else
                                ended.push_back(std::move(pending.second));
                        }
                        pending_.erase(pending_.begin() + static_cast<std::ptrdiff_t>(waiting),
                                       pending_.end());
                    }

                    for (PendingBlock& pending : failed)
                    {
                        recover(pending.second, pending.first);
                        if (pending.second != nullptr)
                            ended.push_back(std::move(pending.second));
                    }
                    return ended;
                }

                /**
                 * @brief Waits on the noted work of a block and on its queue when it has one, then
                 *        re-zeroes its fold counter cell; a block whose cell cannot be written is
                 *        freed and left null.
                 */
                void recover(std::unique_ptr<ScratchBlock>& block,
                             const std::vector<sycl::event>& work) const noexcept
                {
                    (void)wait_for_scratch_work(work, block->storage->block().queue(), *watcher_);
                    try
                    {
                        const std::uint32_t zero = 0;
                        block->storage->copy_from_host(
                            &zero, block->capacity - K_FOLD_COUNTER_BYTES, K_FOLD_COUNTER_BYTES);
                    }
                    catch (const std::exception& error)
                    {
                        SB_LOG_WARN(K_ENGINE_LOG_CATEGORY,
                                    "A scratch block's fold counter could not be re-zeroed ({}); "
                                    "the block is freed.", error.what());
                        block.reset();
                    }
                }

                /** @brief Waits on the work of every held block, outside the mutex, then frees them. */
                void drain() noexcept
                {
                    std::vector<PendingBlock> drained;
                    {
                        const std::lock_guard<std::mutex> lock(guard_);
                        drained.swap(pending_);
                    }
                    for (PendingBlock& pending : drained)
                        (void)wait_for_scratch_work(pending.first,
                                                    pending.second->storage->block().queue(),
                                                    *watcher_);
                }

                /** @brief Returns how many blocks wait for their work. */
                [[nodiscard]] std::size_t count() const
                {
                    const std::lock_guard<std::mutex> lock(guard_);
                    return pending_.size();
                }

            private:
                /// @brief A returned block and the events of the work on it.
                using PendingBlock =
                    std::pair<std::vector<sycl::event>, std::unique_ptr<ScratchBlock>>;

                /// @brief Reads and waits on the work; never null.
                std::shared_ptr<const ScratchWorkWatcher> watcher_;

                /// @brief Serialises every read and write of pending_; no wait runs under it.
                mutable std::mutex guard_;

                /// @brief The held blocks, in return order.
                std::vector<PendingBlock> pending_;
        };
    } // namespace Detail
} // namespace SushiBLAS
