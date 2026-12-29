/**************************************************************************/
/* scratch_block.hpp                                                      */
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
 * @file scratch_block.hpp
 * @brief Declares the device scratch allocation a shelf lends.
 * @author Mustafa Garip
 */

#pragma once

#include <atomic>
#include <optional>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/tensor/storage.hpp>
#include <SushiBLAS/engine/scratch_block_return.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /** @brief Holds the number of size classes: 128, 256, 512, 1024, 2048 and 4096 bytes. */
        inline constexpr std::size_t K_SCRATCH_CLASS_COUNT = 6;

        /** @brief Holds the size class of a block above the largest class. */
        inline constexpr std::size_t K_SCRATCH_UNPOOLED = K_SCRATCH_CLASS_COUNT;

        /** @brief Holds the bytes of the fold counter cell at the end of every block. */
        inline constexpr std::size_t K_FOLD_COUNTER_BYTES = sizeof(std::uint32_t);

        /**
         * @brief Returns the bytes a block needs to lend @p bytes and keep its fold counter cell
         *        after them, aligned for a std::uint32_t.
         */
        [[nodiscard]] inline constexpr std::size_t
        scratch_bytes_with_counter(std::size_t bytes) noexcept
        {
            const std::size_t aligned =
                (bytes + K_FOLD_COUNTER_BYTES - 1) / K_FOLD_COUNTER_BYTES * K_FOLD_COUNTER_BYTES;
            return aligned + K_FOLD_COUNTER_BYTES;
        }

        static_assert(scratch_bytes_with_counter(1) == 8 && scratch_bytes_with_counter(124) == 128,
                      "The counter cell follows the lent bytes, aligned for a std::uint32_t.");

        /**
         * @struct ScratchBlock
         * @brief Holds one allocation the shelf lends and the count of handles on it.
         *
         * The last K_FOLD_COUNTER_BYTES of the capacity are the fold counter cell.
         */
        struct ScratchBlock
        {
            /** @brief The allocation the block source served. */
            SushiRuntime::sushi_ptr<Storage> storage;

            /** @brief The device queue that owns the allocation. */
            std::size_t device_index = 0;

            /** @brief The size class, or K_SCRATCH_UNPOOLED. */
            std::size_t size_class = K_SCRATCH_UNPOOLED;

            /** @brief The bytes allocated, the counter cell included; a multiple of 4. */
            std::size_t capacity = 0;

            /** @brief Where the block returns to; set only while the block is lent. */
            SushiRuntime::sushi_ptr<ScratchBlockReturn> shelf;

            /** @brief The number of ScratchBuffer handles on the block. */
            std::atomic<std::int32_t> handles{0};

            /** @brief The events of the work on the block; written under the shelf's mutex. */
            std::vector<sycl::event> returned_after;

            /** @brief The in-order queue its lease ran on, kept while its work may run. */
            std::optional<sycl::queue> ordered_queue;

            /** @brief The bytes the hold of recordings counts for it; 0 for any other lease. */
            std::size_t recorded_bytes = 0;

            /** @brief Returns the fold counter cell: the last K_FOLD_COUNTER_BYTES of capacity. */
            [[nodiscard]] std::uint32_t* fold_counter() const noexcept
            {
                return reinterpret_cast<std::uint32_t*>(
                    static_cast<std::byte*>(storage->allocation_base()) + capacity -
                    K_FOLD_COUNTER_BYTES);
            }
        };
    } // namespace Detail
} // namespace SushiBLAS