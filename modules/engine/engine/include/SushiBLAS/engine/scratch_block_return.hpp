/**************************************************************************/
/* scratch_block_return.hpp                                              */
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
 * @file scratch_block_return.hpp
 * @brief Declares ScratchBlockReturn, the port a lent scratch block returns through.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/ref_counted.hpp>

namespace SushiBLAS
{
    namespace Detail
    {
        struct ScratchBlock;

        /**
         * @brief Takes the work and the return of a lent scratch block; ScratchShelf implements it.
         * @see modules/engine/engine/README.md
         */
        class ScratchBlockReturn : public SushiRuntime::RefCounted
        {
            public:
                ScratchBlockReturn(const ScratchBlockReturn&) = delete;
                ScratchBlockReturn& operator=(const ScratchBlockReturn&) = delete;
                ScratchBlockReturn(ScratchBlockReturn&&) = delete;
                ScratchBlockReturn& operator=(ScratchBlockReturn&&) = delete;
                ~ScratchBlockReturn() override = default;

                /**
                 * @brief Adds @p events to the work on a lent block.
                 * @throws std::bad_alloc when the list cannot grow.
                 */
                virtual void note_work(ScratchBlock* block,
                                       const std::vector<sycl::event>& events) = 0;

                /**
                 * @brief Takes back a block whose last handle was dropped.
                 * @param failed Whether the holder dropped it while an exception was in flight.
                 */
                virtual void give_back_lent(ScratchBlock* block, bool failed) noexcept = 0;

            protected:
                /** @brief Lets an adapter construct itself; the port is never built alone. */
                ScratchBlockReturn() = default;
        };
    } // namespace Detail
} // namespace SushiBLAS
