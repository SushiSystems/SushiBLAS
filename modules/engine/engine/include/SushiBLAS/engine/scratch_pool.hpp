/**************************************************************************/
/* scratch_pool.hpp                                                       */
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
 * @file scratch_pool.hpp
 * @brief Declares ScratchPool, the owner of the scratch blocks an Engine lends.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/engine/scratch_block_source.hpp>
#include <SushiBLAS/engine/scratch_shelf.hpp>

namespace SushiBLAS
{
    /**
     * @class ScratchPool
     * @brief Owns the shelf of scratch blocks that ScratchBuffer leases come from.
     * @see modules/engine/engine/README.md
     */
    class ScratchPool final
    {
        public:
            /**
             * @brief Builds an empty pool over a block source, such as a RuntimeScratchSource
             *        for device memory or a HostScratchSource.
             * @param source Serves every block; must outlive the pool. A ScratchBuffer leased here
             *        may outlive the pool while its memory does.
             */
            explicit ScratchPool(ScratchBlockSource& source)
                : shelf_(SushiRuntime::make_sushi<Detail::ScratchShelf>(source))
            {

            }

            ScratchPool(const ScratchPool&) = delete;
            ScratchPool& operator=(const ScratchPool&) = delete;
            ScratchPool(ScratchPool&&) = delete;
            ScratchPool& operator=(ScratchPool&&) = delete;

            /**
             * @brief Closes the shelf: waits on the work of every pending block, frees every idle
             *        one and lets go of the source; a lender that outlives the pool lends nothing.
             */
            ~ScratchPool()
            {
                shelf_->close();
            }

            /** @brief Returns the shelf ScratchBuffer takes blocks from; never null. */
            [[nodiscard]] const SushiRuntime::sushi_ptr<Detail::ScratchShelf>& shelf() const noexcept
            {
                return shelf_;
            }

            /** @brief Returns how many blocks sit idle in the pool. */
            [[nodiscard]] std::size_t idle_block_count() const { return shelf_->idle_block_count(); }

            /** @brief Returns how many returned blocks wait in the pool for the work that used them. */
            [[nodiscard]] std::size_t pending_block_count() const { return shelf_->pending_block_count(); }

            /** @brief Frees every idle block; blocks out on lease are not touched. */
            void trim() { shelf_->trim(); }

        private:
            /// @brief The shared shelf; lent blocks and lenders hold it too.
            SushiRuntime::sushi_ptr<Detail::ScratchShelf> shelf_;
    };
} // namespace SushiBLAS
