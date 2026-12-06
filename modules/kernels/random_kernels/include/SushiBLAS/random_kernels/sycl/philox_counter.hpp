/**************************************************************************/
/* philox_counter.hpp                                                     */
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
 * @file philox_counter.hpp
 * @brief Defines PhiloxCounter, the seed and stream offset that map a block index to Philox words.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstdint>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Random
            {
                /**
                 * @brief Maps a block index to the four words of the (seed, stream) Philox stream.
                 * @see modules/kernels/random_kernels/README.md
                 */
                class PhiloxCounter final
                {
                    public:
                        /** @brief Fixes the seed and the stream offset of the counter. */
                        PhiloxCounter(uint64_t seed, uint64_t stream) noexcept
                            : seed_(seed), stream_(stream)
                        {

                        }

                        /** @brief Returns the seed. */
                        [[nodiscard]] uint64_t seed() const noexcept { return seed_; }

                        /** @brief Returns the stream offset. */
                        [[nodiscard]] uint64_t stream() const noexcept { return stream_; }

                        /** @brief Returns the four words of block @p index. */
                        [[nodiscard]] std::array<uint32_t, 4> block(uint64_t index) const
                        {
                            return philox_block(seed_, stream_, index);
                        }

                    private:
                        /// @brief The seed of the stream.
                        uint64_t seed_;

                        /// @brief The offset of the stream.
                        uint64_t stream_;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
