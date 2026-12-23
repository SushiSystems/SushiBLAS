/**************************************************************************/
/* magnitude_key.hpp                                                      */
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
 * @file magnitude_key.hpp
 * @brief Declares the unsigned key that orders magnitudes as an index reduction compares them.
 * @author Mustafa Garip
 * @see docs/design/KERNEL_THROUGHPUT/LEVEL1_REDUCTIONS.md
 */

#pragma once

#include <cstdint>
#include <limits>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/reduction/reduce_1d.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        /** @brief Names the unsigned integer as wide as the real type R. */
        template<typename R>
        using MagnitudeKeyOf = std::conditional_t<
            sizeof(R) == 8, std::uint64_t,
            std::conditional_t<sizeof(R) == 4, std::uint32_t, std::uint16_t>>;

        /**
         * @brief Returns the key of magnitude @p m at index @p i: the bits of m without its
         *        sign, which order magnitudes as their values do; the largest key for a NaN at
         *        index 0 and the smallest for a NaN elsewhere, the rule of the reference iamax.
         * @pre m is a magnitude: zero, positive, infinite or a NaN.
         */
        template<typename R>
        [[nodiscard]] inline MagnitudeKeyOf<R> magnitude_key(R m, std::int64_t i) noexcept
        {
            using Key = MagnitudeKeyOf<R>;
            static_assert(sizeof(Key) == sizeof(R), "A magnitude key is as wide as its value.");

            if (Detail::is_nan(m))
                return i == 0 ? std::numeric_limits<Key>::max() : Key{0};
            constexpr Key K_SIGN = static_cast<Key>(Key{1} << (8 * sizeof(Key) - 1));
            return static_cast<Key>(sycl::bit_cast<Key>(m) & static_cast<Key>(~K_SIGN));
        }
    } // namespace Reduce
} // namespace SushiBLAS
