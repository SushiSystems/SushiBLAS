/**************************************************************************/
/* late_count_hold.hpp                                                    */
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
 * @file late_count_hold.hpp
 * @brief Declares LateCountHold, which keeps late-count tasks' storages while a recording lives.
 * @author Mustafa Garip
 */

#pragma once

#include <mutex>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <utility>

#include <SushiRuntime/api/data/buffer.hpp>
#include <SushiRuntime/api/data/buffer_storage.hpp>
#include <SushiRuntime/api/runtime/runtime.hpp>
#include <SushiRuntime/core/result.hpp>
#include <SushiRuntime/region/liveness.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/tensor/tensor.hpp>

#include <SushiBLAS/engine/late_count_keeper.hpp>
#include <SushiBLAS/engine/operand_set.hpp>

namespace SushiBLAS
{
    /**
     * @brief Keeps the storages of late-count tasks alive for as long as its owner keeps the
     *        recording that holds them.
     *
     * A dynamic node's kernel capture cannot hold storage, so a token stands in for it. The
     * owner of the graph owns the hold; TaskRecorder only records into it. Thread-safe.
     * @see modules/engine/engine/README.md
     */
    class LateCountHold final : public LateCountKeeper
    {
        public:
            /**
             * @brief Binds the hold to the runtime its counts are borrowed from.
             * @param runtime Must outlive this hold.
             */
            explicit LateCountHold(SushiRuntime::Runtime& runtime) noexcept
                : runtime_(&runtime)
            {

            }

            LateCountHold(const LateCountHold&) = delete;
            LateCountHold& operator=(const LateCountHold&) = delete;
            LateCountHold(LateCountHold&&) = delete;
            LateCountHold& operator=(LateCountHold&&) = delete;
            /** @brief Releases every kept token, as release() does. */
            ~LateCountHold() = default;

            /**
             * @brief Makes the owner token of a late task and borrows its count under it.
             * @return The token, which holds every storage of operands and of count, and the
             *         count's allocation as words the token owns.
             * @throws std::runtime_error when the runtime refuses the count's residency.
             * @pre count has storage.
             */
            [[nodiscard]] LateCount borrow(const OperandSet& operands,
                                           const Tensor& count) const override
            {
                Internal::StorageKeepAlive held = operands.retained();
                held.retain(count.storage);
                LateCount late;
                late.owner = SushiRuntime::LivenessToken(
                    new SushiRuntime::Liveness(),
                    [held = std::move(held)](SushiRuntime::Liveness* life) mutable
                    {
                        // An observer keeps the deleter alive, so the storages drop here.
                        held = Internal::StorageKeepAlive();
                        delete life;
                    });

                const Storage& storage = *count.storage;
                SushiRuntime::Result<SushiRuntime::Buffer<std::uint32_t>> words =
                    runtime_->interop().borrow<std::uint32_t>(
                        static_cast<std::uint32_t*>(storage.allocation_base()),
                        storage.size_bytes() / sizeof(std::uint32_t),
                        SushiRuntime::DeviceIndex{storage.require_device_index("A late count")},
                        storage.residency(),
                        late.owner);
                SB_THROW_IF(!words, "The late count could not be borrowed: {}",
                            words.error().message);
                late.words = std::move(*words);
                return late;
            }

            /** @brief Keeps the token and the borrowed words of late until release(). */
            void keep(LateCount late) override
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                held_.push_back(std::move(late));
            }

            /** @brief Drops every kept late count, once no recording that needs them will run again. */
            void release() noexcept
            {
                std::vector<LateCount> dropped;
                {
                    const std::lock_guard<std::mutex> lock(mutex_);
                    dropped.swap(held_);
                }
            }

            /** @brief Returns how many late counts are kept. */
            [[nodiscard]] std::size_t held_count() const
            {
                const std::lock_guard<std::mutex> lock(mutex_);
                return held_.size();
            }

        private:
            /// @brief The runtime counts are borrowed from; never null.
            SushiRuntime::Runtime* runtime_;

            /// @brief Serialises every use of held_.
            mutable std::mutex mutex_;

            /// @brief The late counts kept, one per late task recorded since the last release.
            std::vector<LateCount> held_;
    };
} // namespace SushiBLAS
