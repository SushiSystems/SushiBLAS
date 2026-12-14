/**************************************************************************/
/* coordinate_split.hpp                                                   */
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
 * @file coordinate_split.hpp
 * @brief Declares split_flat, which turns a flat row-major index into its coordinates.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <SushiBLAS/launch/fast_divisor.hpp>

namespace SushiBLAS
{
    namespace Launch
    {
        /**
         * @brief Splits a flat row-major index, the last axis fastest, into one coordinate per axis.
         * @tparam Rank The number of axes, one to four.
         * @param extents The extent of each axis; every one but the first must be positive.
         * @pre flat lies in `[0, extents[0] * ... * extents[Rank - 1])`.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Rank>
        [[nodiscard]] constexpr std::array<int64_t, Rank> split_flat(
            int64_t flat, const std::array<int64_t, Rank>& extents) noexcept
        {
            static_assert(Rank >= 1 && Rank <= 4, "A flat index splits into one to four axes.");

            std::array<int64_t, Rank> at{};
            int64_t rest = flat;
            for (std::size_t k = Rank - 1; k > 0; --k)
            {
                at[k] = rest % extents[k];
                rest = rest / extents[k];
            }
            at[0] = rest;
            return at;
        }

        /**
         * @brief Precomputes fast divisors to split flat row-major indices into Rank coordinates.
         *
         * Selects FastDivisor32 when total elements fit uint32_t and FastDivisor64 above 2^32 - 1.
         * @tparam Rank The number of axes, one to four.
         * @see modules/foundation/launch/README.md
         */
        template<std::size_t Rank>
        class CoordinateSplit
        {
            static_assert(Rank >= 1 && Rank <= 4, "A flat index splits into one to four axes.");

            public:
                /** @brief Builds a splitter for a row-major grid of @p extents. */
                explicit CoordinateSplit(const std::array<int64_t, Rank>& extents)
                {
                    std::uint64_t total = 1ULL;
                    bool fits_32 = true;
                    for (std::size_t k = 0; k < Rank; ++k)
                    {
                        const std::uint64_t extent =
                            extents[k] > 0 ? static_cast<std::uint64_t>(extents[k]) : 0ULL;
                        if (extent == 0ULL)
                        {
                            total = 0ULL;
                            break;
                        }
                        if (total > std::numeric_limits<std::uint32_t>::max() / extent)
                            fits_32 = false;
                        total *= extent;
                    }
                    use_32_ = fits_32;

                    if constexpr (Rank > 1)
                    {
                        for (std::size_t k = 1; k < Rank; ++k)
                        {
                            const std::uint64_t d = static_cast<std::uint64_t>(extents[k]);
                            div64_[k - 1] = FastDivisor64(d);
                            if (use_32_)
                                div32_[k - 1] = FastDivisor32(static_cast<std::uint32_t>(d));
                        }
                    }
                }

                /** @brief Returns whether the splitter uses 32-bit fast divisors. */
                [[nodiscard]] bool uses_32_bit() const noexcept { return use_32_; }

                /** @brief Splits flat index @p flat into Rank row-major coordinates. */
                [[nodiscard]] std::array<int64_t, Rank> split(int64_t flat) const noexcept
                {
                    std::array<int64_t, Rank> at{};
                    if constexpr (Rank == 1)
                    {
                        at[0] = flat;
                        return at;
                    }
                    else if (use_32_)
                    {
                        std::uint32_t rest = static_cast<std::uint32_t>(flat);
                        for (std::size_t k = Rank - 1; k > 0; --k)
                        {
                            const DivMod32 dm = div32_[k - 1].divmod(rest);
                            at[k] = static_cast<int64_t>(dm.remainder);
                            rest = dm.quotient;
                        }
                        at[0] = static_cast<int64_t>(rest);
                        return at;
                    }
                    else
                    {
                        std::uint64_t rest = static_cast<std::uint64_t>(flat);
                        for (std::size_t k = Rank - 1; k > 0; --k)
                        {
                            const DivMod64 dm = div64_[k - 1].divmod(rest);
                            at[k] = static_cast<int64_t>(dm.remainder);
                            rest = dm.quotient;
                        }
                        at[0] = static_cast<int64_t>(rest);
                        return at;
                    }
                }

            private:
                static constexpr std::size_t K_DIVISOR_COUNT = Rank > 1 ? Rank - 1 : 1;

                /** @brief Precomputed 32-bit divisors for axes 1 .. Rank - 1. */
                std::array<FastDivisor32, K_DIVISOR_COUNT> div32_{};

                /** @brief Precomputed 64-bit divisors for axes 1 .. Rank - 1. */
                std::array<FastDivisor64, K_DIVISOR_COUNT> div64_{};

                /** @brief True when total elements fit uint32_t and div32_ is used. */
                bool use_32_ = true;
        };
    } // namespace Launch
} // namespace SushiBLAS
