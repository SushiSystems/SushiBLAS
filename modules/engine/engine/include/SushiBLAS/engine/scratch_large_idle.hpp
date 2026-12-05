/**************************************************************************/
/* scratch_large_idle.hpp                                                 */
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
 * @file scratch_large_idle.hpp
 * @brief Declares the idle scratch blocks above the size classes, kept under a ceiling of bytes.
 * @author Mustafa Garip
 * @see modules/engine/engine/README.md
 */

#pragma once

#include <cstddef>
#include <memory>
#include <vector>

#include <SushiBLAS/engine/scratch_block.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /** @brief Holds the most bytes of idle blocks above the size classes one device keeps. */
        inline constexpr std::size_t K_SCRATCH_LARGE_IDLE_BYTES = std::size_t{256} << 20;

        /** @brief Holds the most idle blocks above the size classes one device keeps. */
        inline constexpr std::size_t K_SCRATCH_LARGE_IDLE_BLOCKS = 32;

        /** @brief Holds how many times the bytes asked for an idle block may hold and still be lent. */
        inline constexpr std::size_t K_SCRATCH_LARGE_FIT = 2;

        /**
         * @brief Keeps the idle blocks of one device that are above the size classes.
         * @see modules/engine/engine/README.md
         */
        class ScratchLargeIdle final
        {
            public:
                /** @brief Reserves the list, so keeping a block never allocates. */
                ScratchLargeIdle()
                {
                    blocks_.reserve(K_SCRATCH_LARGE_IDLE_BLOCKS);
                }

                /**
                 * @brief Hands out the smallest idle block that holds bytes and at most
                 *        K_SCRATCH_LARGE_FIT times as much.
                 * @return Null when no idle block fits.
                 */
                [[nodiscard]] std::unique_ptr<ScratchBlock> take(std::size_t bytes) noexcept
                {
                    std::size_t found = blocks_.size();
                    for (std::size_t index = 0; index < blocks_.size(); ++index)
                    {
                        const std::size_t capacity = blocks_[index]->capacity;
                        if (capacity < bytes || capacity / K_SCRATCH_LARGE_FIT > bytes)
                            continue;
                        if (found == blocks_.size() || capacity < blocks_[found]->capacity)
                            found = index;
                    }
                    if (found == blocks_.size())
                        return nullptr;

                    std::unique_ptr<ScratchBlock> block = std::move(blocks_[found]);
                    blocks_[found] = std::move(blocks_.back());
                    blocks_.pop_back();
                    bytes_ -= block->capacity;
                    return block;
                }

                /**
                 * @brief Keeps block idle when the list and the ceiling of bytes have room for it.
                 * @return The block when it was not kept, for the caller to free; else null.
                 */
                [[nodiscard]] std::unique_ptr<ScratchBlock> keep(std::unique_ptr<ScratchBlock> block) noexcept
                {
                    if (blocks_.size() >= K_SCRATCH_LARGE_IDLE_BLOCKS ||
                        block->capacity > K_SCRATCH_LARGE_IDLE_BYTES - bytes_)
                        return block;

                    bytes_ += block->capacity;
                    blocks_.push_back(std::move(block));
                    return nullptr;
                }

                /** @brief Returns how many blocks sit idle. */
                [[nodiscard]] std::size_t count() const noexcept
                {
                    return blocks_.size();
                }

                /** @brief Returns the bytes the idle blocks hold. */
                [[nodiscard]] std::size_t bytes() const noexcept
                {
                    return bytes_;
                }

                /** @brief Moves every idle block into released, for the caller to free. */
                void release_into(std::vector<std::unique_ptr<ScratchBlock>>& released)
                {
                    for (auto& block : blocks_)
                        released.push_back(std::move(block));
                    blocks_.clear();
                    bytes_ = 0;
                }

            private:
                /// @brief The idle blocks, in no order.
                std::vector<std::unique_ptr<ScratchBlock>> blocks_;

                /// @brief The bytes blocks_ holds, at most K_SCRATCH_LARGE_IDLE_BYTES.
                std::size_t bytes_ = 0;
        };
    } // namespace Detail
} // namespace SushiBLAS