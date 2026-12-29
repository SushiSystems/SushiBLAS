/**************************************************************************/
/* shelf_scratch_lending.hpp                                              */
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
 * @file shelf_scratch_lending.hpp
 * @brief Declares ShelfScratchLending, which leases scratch from the shelf of a ScratchPool.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>
#include <SushiBLAS/engine/scratch_lending.hpp>
#include <SushiBLAS/engine/recorded_scratch.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>

namespace SushiBLAS
{
    /**
     * @brief Leases scratch from a pool's shelf, on the device of the queue the body was given or
     *        on device 0 when it holds none, as on a host engine.
     * @see modules/engine/engine/README.md
     */
    class ShelfScratchLending final : public ScratchLending
    {
        public:
            /** @brief Binds the lending to the shelf of @p pool. */
            explicit ShelfScratchLending(ScratchPool& pool) : shelf_(pool.shelf())
            {

            }

            /**
             * @brief Leases at least @p bytes from the shelf, kept with the task while a command
             *        graph records its body; nothing when bytes is zero.
             * @throws std::runtime_error when the pool is gone, its source drives no such queue,
             *         the allocation fails or the recordings hold too much.
             */
            [[nodiscard]] ScratchBuffer lease(std::size_t bytes,
                                              const KernelPairDispatcher& dispatcher) const override
            {
                if (bytes == 0)
                    return ScratchBuffer();

                if (!dispatcher.has_queue())
                    return ScratchBuffer(shelf_, bytes, 0);
                const sycl::queue& queue = dispatcher.queue();
                const std::size_t device_index = shelf_->device_index_of(queue);
                if (Detail::RecordedScratch* const recorded = dispatcher.recorded_scratch())
                {
                    const auto make = [&]
                    {
                        return ScratchBuffer::for_recording(shelf_, bytes, device_index);
                    };
                    return recorded->lease(bytes, device_index, make);
                }
                return ScratchBuffer(shelf_, bytes, device_index, &queue);
            }

        private:
            /// @brief The shelf every lease is taken from; never null.
            SushiRuntime::sushi_ptr<Detail::ScratchShelf> shelf_;
    };
} // namespace SushiBLAS
