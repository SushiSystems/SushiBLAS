/**************************************************************************/
/* positioned_philox_counter.hpp                                          */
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
 * @file positioned_philox_counter.hpp
 * @brief Defines PositionedPhiloxCounter, a counter whose seed and stream offset are read from memory when used.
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
                 * @brief Maps a block index to Philox words, reading the seed and the offset from two words at each call.
                 * @see modules/kernels/random_kernels/README.md
                 */
                class PositionedPhiloxCounter final
                {
                    public:
                        /** @brief Binds the counter to @p words, the seed followed by the offset; they must outlive it. */
                        explicit PositionedPhiloxCounter(const uint64_t* words) noexcept
                            : words_(words)
                        {

                        }

                        /** @brief Returns the seed held in the first word now. */
                        [[nodiscard]] uint64_t seed() const noexcept { return words_[0]; }

                        /** @brief Returns the stream offset held in the second word now. */
                        [[nodiscard]] uint64_t stream() const noexcept { return words_[1]; }

                        /** @brief Returns the four words of block @p index. */
                        [[nodiscard]] std::array<uint32_t, 4> block(uint64_t index) const
                        {
                            return philox_block(words_[0], words_[1], index);
                        }

                    private:
                        /// @brief The address of the seed, followed by the offset.
                        const uint64_t* words_;
                };
            } // namespace Random
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
