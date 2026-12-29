/**************************************************************************/
/* scratch_lending.hpp                                                    */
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
 * @file scratch_lending.hpp
 * @brief Declares ScratchLending, the port a ScratchLender leases scratch through.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>

namespace SushiBLAS
{
    /**
     * @brief Leases scratch to a task body at submit; ShelfScratchLending serves it from a pool,
     *        a test double from anywhere.
     * @see modules/engine/engine/README.md
     */
    class ScratchLending
    {
        public:
            ScratchLending(const ScratchLending&) = delete;
            ScratchLending& operator=(const ScratchLending&) = delete;
            ScratchLending(ScratchLending&&) = delete;
            ScratchLending& operator=(ScratchLending&&) = delete;
            virtual ~ScratchLending() = default;

            /**
             * @brief Leases at least @p bytes on the device of the dispatcher's queue; nothing when
             *        bytes is zero.
             *
             * With a recorded_scratch() on the dispatcher the block stays with the task, and every
             * recording of its body is lent the same one.
             * @throws std::runtime_error when no block can be lent.
             */
            [[nodiscard]] virtual ScratchBuffer
            lease(std::size_t bytes, const KernelPairDispatcher& dispatcher) const = 0;

        protected:
            /** @brief Lets an adapter construct itself; the port is never built alone. */
            ScratchLending() = default;
    };
} // namespace SushiBLAS
