/**************************************************************************/
/* recorded_scratch.hpp                                                   */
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
 * @file recorded_scratch.hpp
 * @brief Declares RecordedScratch, the blocks a task body leased while a command graph recorded it.
 * @author Mustafa Garip
 * @see modules/engine/engine/README.md
 */

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include <SushiBLAS/engine/scratch.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /**
         * @brief Keeps the scratch a task's body leases while a command graph records it, so the
         *        launches and every later recording of the body name the same blocks for the task's
         *        life.
         * @see modules/engine/engine/README.md
         */
        class RecordedScratch final
        {
            public:
                /** @brief Starts one recording of the body, whose leases may take every kept block. */
                void begin_recording() noexcept
                {
                    for (Kept& kept : kept_)
                        kept.is_taken = false;
                }

                /**
                 * @brief Returns the block an earlier recording leased for @p bytes, or keeps the one
                 *        @p make leases; a recording never takes one block twice.
                 * @tparam Make Callable `ScratchBuffer()` that leases @p bytes for a recording, on
                 *         the device @p device_index names.
                 * @throws What @p make throws; nothing is kept then.
                 */
                template <typename Make>
                [[nodiscard]] ScratchBuffer lease(std::size_t bytes, std::size_t device_index,
                                                  Make&& make)
                {
                    for (Kept& kept : kept_)
                    {
                        if (kept.is_taken || kept.device_index != device_index ||
                            kept.lease.bytes() != bytes)
                            continue;
                        kept.is_taken = true;
                        return kept.lease;
                    }
                    kept_.push_back(Kept{std::forward<Make>(make)(), device_index, true});
                    return kept_.back().lease;
                }

                /** @brief Returns how many blocks are kept. */
                [[nodiscard]] std::size_t block_count() const noexcept { return kept_.size(); }

            private:
                /** @brief Holds one block a recording leased. */
                struct Kept
                {
                        ScratchBuffer lease;          /**< The handle that keeps the block. */
                        std::size_t device_index = 0; /**< The device it was leased on. */
                        bool is_taken = false; /**< Whether the current recording leased it. */
                };

                /// @brief The blocks, in the order the body first leased them.
                std::vector<Kept> kept_;
        };
    } // namespace Detail
} // namespace SushiBLAS
