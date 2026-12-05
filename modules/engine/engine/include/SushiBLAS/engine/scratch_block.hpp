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
#include <cstddef>
#include <cstdint>

#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/tensor/storage.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        /** @brief Holds the number of size classes: 128, 256, 512, 1024, 2048 and 4096 bytes. */
        inline constexpr std::size_t K_SCRATCH_CLASS_COUNT = 6;

        /** @brief Holds the size class of a block above the largest class. */
        inline constexpr std::size_t K_SCRATCH_UNPOOLED = K_SCRATCH_CLASS_COUNT;

        class ScratchShelf;

        /**
         * @struct ScratchBlock
         * @brief Holds one allocation the shelf lends and the count of handles on it.
         */
        struct ScratchBlock
        {
            /** @brief The allocation the block source served. */
            SushiRuntime::sushi_ptr<Storage> storage;

            /** @brief The device queue that owns the allocation. */
            std::size_t device_index = 0;

            /** @brief The size class, or K_SCRATCH_UNPOOLED. */
            std::size_t size_class = K_SCRATCH_UNPOOLED;

            /** @brief The bytes the allocation holds. */
            std::size_t capacity = 0;

            /** @brief The shelf the block returns to; set only while the block is lent. */
            SushiRuntime::sushi_ptr<ScratchShelf> shelf;

            /** @brief The number of ScratchBuffer handles on the block. */
            std::atomic<std::int32_t> handles{0};
        };
    } // namespace Detail
} // namespace SushiBLAS