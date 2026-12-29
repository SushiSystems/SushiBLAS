/**************************************************************************/
/* scratch_lender.hpp                                                     */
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
 * @file scratch_lender.hpp
 * @brief Declares ScratchLender, the copyable handle a task body leases its scratch through.
 * @author Mustafa Garip
 */

#pragma once

#include <memory>
#include <cstddef>
#include <utility>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/launch/recording_queue.hpp>

#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/scratch_lending.hpp>
#include <SushiBLAS/engine/shelf_scratch_lending.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>

namespace SushiBLAS
{
    /**
     * @brief Leases scratch to a task body at submit through a ScratchLending it shares with its
     *        copies; an operation takes one at record time and the body captures it by value.
     * @see modules/engine/engine/README.md
     */
    class ScratchLender final
    {
        public:
            /**
             * @brief Tells whether a lease taken while a command graph records the body stays with
             *        the task, so a body that leases may promise fixed work.
             * @see modules/engine/engine/README.md
             */
            static constexpr bool K_KEEPS_RECORDED_LEASES = Device::K_TELLS_RECORDING;

            /** @brief Leases from the shelf of @p pool. */
            explicit ScratchLender(ScratchPool& pool)
                : lending_(std::make_shared<const ShelfScratchLending>(pool))
            {

            }

            /**
             * @brief Leases through @p lending, such as a test double.
             * @throws std::runtime_error when lending is null.
             */
            explicit ScratchLender(std::shared_ptr<const ScratchLending> lending)
                : lending_(std::move(lending))
            {
                SB_THROW_IF(lending_ == nullptr, "A scratch lender needs a lending.");
            }

            /**
             * @brief Leases at least @p bytes on the device of the dispatcher's queue; nothing when
             *        bytes is zero.
             *
             * The body hands the lease the work that uses it through return_after().
             * @throws std::runtime_error as the lending states.
             */
            [[nodiscard]] ScratchBuffer lease(std::size_t bytes,
                                              const KernelPairDispatcher& dispatcher) const
            {
                return lending_->lease(bytes, dispatcher);
            }

        private:
            /// @brief The lending every lease goes through; never null.
            std::shared_ptr<const ScratchLending> lending_;
    };
} // namespace SushiBLAS
