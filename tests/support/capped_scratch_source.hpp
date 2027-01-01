/**************************************************************************/
/* capped_scratch_source.hpp                                              */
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
 * @file capped_scratch_source.hpp
 * @brief Declares CappedScratchSource, a ScratchBlockSource that has no block above a size.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <new>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/engine/scratch_block_source.hpp>
#include <SushiBLAS/tensor/storage.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Passes requests up to a size on to another source and refuses the larger ones, so
         *        a test asks for a large block without allocating it.
         */
        class CappedScratchSource final : public ScratchBlockSource
        {
            public:
                /**
                 * @brief Builds a source over @p source, which must outlive it.
                 * @param largest The most bytes one block may have.
                 */
                CappedScratchSource(ScratchBlockSource& source, std::size_t largest) noexcept
                    : source_(source), largest_(largest)
                {

                }

                /** @brief Returns the device count of the source behind it. */
                [[nodiscard]] std::size_t device_count() const override
                {
                    return source_.device_count();
                }

                /** @brief Returns the index the source behind it gives @p queue. */
                [[nodiscard]] std::size_t device_index_of(const sycl::queue& queue) const override
                {
                    return source_.device_index_of(queue);
                }

                /**
                 * @brief Serves a block from the source behind it.
                 * @throws std::bad_alloc when @p bytes pass the largest block.
                 */
                [[nodiscard]] SushiRuntime::sushi_ptr<Storage> serve(
                    std::size_t bytes, std::size_t device_index) override
                {
                    if (bytes > largest_)
                        throw std::bad_alloc();
                    return source_.serve(bytes, device_index);
                }

            private:
                /// @brief The source that serves the blocks.
                ScratchBlockSource& source_;

                /// @brief The most bytes one block may have.
                std::size_t largest_;
        };
    } // namespace Test
} // namespace SushiBLAS
