/**************************************************************************/
/* fast_divisor.hpp                                                       */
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
 * @file fast_divisor.hpp
 * @brief Declares SYCL-free FastDivisor32 and FastDivisor64 for Granlund-Montgomery division.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <stdexcept>

#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
#include <sycl/sycl.hpp>
#endif

namespace SushiBLAS
{
    namespace Launch
    {
        namespace Detail
        {
            /** @brief Returns the upper 32 bits of the 64-bit unsigned product `a * b`. */
            [[nodiscard]] inline constexpr std::uint32_t mul_hi_u32(std::uint32_t a,
                                                                    std::uint32_t b) noexcept
            {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                if (!__builtin_is_constant_evaluated())
                    return sycl::mul_hi(a, b);
#endif
                return static_cast<std::uint32_t>((static_cast<std::uint64_t>(a) * b) >> 32u);
            }

            /** @brief Returns the upper 64 bits of the 128-bit unsigned product `a * b`. */
            [[nodiscard]] inline constexpr std::uint64_t mul_hi_u64(std::uint64_t a,
                                                                    std::uint64_t b) noexcept
            {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
                if (!__builtin_is_constant_evaluated())
                    return sycl::mul_hi(a, b);
#endif
#if defined(__SIZEOF_INT128__) && (!defined(__SYCL_DEVICE_ONLY__) || defined(__NVPTX__))
                return static_cast<std::uint64_t>(
                    (static_cast<unsigned __int128>(a) * static_cast<unsigned __int128>(b)) >> 64u);
#else
                const std::uint64_t a_lo = a & 0xFFFFFFFFULL;
                const std::uint64_t a_hi = a >> 32u;
                const std::uint64_t b_lo = b & 0xFFFFFFFFULL;
                const std::uint64_t b_hi = b >> 32u;

                const std::uint64_t p0 = a_lo * b_lo;
                const std::uint64_t p1 = a_hi * b_lo;
                const std::uint64_t p2 = a_lo * b_hi;
                const std::uint64_t p3 = a_hi * b_hi;

                const std::uint64_t mid = (p0 >> 32u) + (p1 & 0xFFFFFFFFULL) + (p2 & 0xFFFFFFFFULL);
                return p3 + (p1 >> 32u) + (p2 >> 32u) + (mid >> 32u);
#endif
            }

            /** @brief Returns `ceil(log2(v))` for positive 32-bit @p v, in `[0, 32]`. */
            [[nodiscard]] inline constexpr unsigned ceil_log2_u32(std::uint32_t v) noexcept
            {
                if (v <= 1u)
                    return 0u;
                std::uint32_t x = v - 1u;
                unsigned bits = 0u;
                while (x != 0u)
                {
                    x >>= 1u;
                    ++bits;
                }
                return bits;
            }

            /** @brief Returns `ceil(log2(v))` for positive 64-bit @p v, in `[0, 64]`. */
            [[nodiscard]] inline constexpr unsigned ceil_log2_u64(std::uint64_t v) noexcept
            {
                if (v <= 1ULL)
                    return 0u;
                std::uint64_t x = v - 1ULL;
                unsigned bits = 0u;
                while (x != 0ULL)
                {
                    x >>= 1u;
                    ++bits;
                }
                return bits;
            }

            /** @brief Returns `floor((hi * 2^64) / d)` given `hi < d`. */
            [[nodiscard]] inline constexpr std::uint64_t udiv_hi64(std::uint64_t hi,
                                                                   std::uint64_t d) noexcept
            {
                std::uint64_t rem = hi;
                std::uint64_t quot = 0ULL;
                for (int bit = 63; bit >= 0; --bit)
                {
                    const bool carry = (rem >> 63u) != 0ULL;
                    rem <<= 1u;
                    if (carry || rem >= d)
                    {
                        rem -= d;
                        quot |= (std::uint64_t{1} << static_cast<unsigned>(bit));
                    }
                }
                return quot;
            }
        } // namespace Detail

        /** @brief Holds the quotient and remainder of one 32-bit unsigned division. */
        struct DivMod32
        {
            std::uint32_t quotient = 0;  /**< Integer quotient `n / d`. */
            std::uint32_t remainder = 0; /**< Integer remainder `n % d`. */
        };

        /** @brief Holds the quotient and remainder of one 64-bit unsigned division. */
        struct DivMod64
        {
            std::uint64_t quotient = 0;  /**< Integer quotient `n / d`. */
            std::uint64_t remainder = 0; /**< Integer remainder `n % d`. */
        };

        /**
         * @brief Precomputes Granlund-Montgomery constants for unsigned 32-bit division by a
         *        positive runtime divisor.
         * @see modules/foundation/launch/README.md
         */
        class FastDivisor32
        {
            public:
                /** @brief Builds the identity divisor (`d = 1`). */
                constexpr FastDivisor32() noexcept = default;

                /**
                 * @brief Precomputes multiplier and shifts for @p divisor.
                 * @throws std::invalid_argument When @p divisor is zero.
                 */
                explicit constexpr FastDivisor32(std::uint32_t divisor)
                    : divisor_(divisor)
                {
                    if (divisor == 0u)
                        throw std::invalid_argument("FastDivisor32: divisor must be positive.");

                    const unsigned s = Detail::ceil_log2_u32(divisor);
                    const std::uint64_t pow2_s = std::uint64_t{1} << s;
                    const std::uint64_t hi = pow2_s - static_cast<std::uint64_t>(divisor);
                    multiplier_ = static_cast<std::uint32_t>(((hi << 32u) / divisor) + 1ULL);
                    shift1_ = s > 0u ? 1u : 0u;
                    shift2_ = s > 1u ? static_cast<std::uint8_t>(s - 1u) : 0u;
                }

                /** @brief Returns the positive divisor stored by this instance. */
                [[nodiscard]] constexpr std::uint32_t divisor() const noexcept { return divisor_; }

                /** @brief Returns `n / divisor()` without hardware integer division. */
                [[nodiscard]] constexpr std::uint32_t div(std::uint32_t n) const noexcept
                {
                    const std::uint32_t t = Detail::mul_hi_u32(multiplier_, n);
                    return (t + ((n - t) >> shift1_)) >> shift2_;
                }

                /** @brief Returns `{n / divisor(), n % divisor()}` in four integer operations. */
                [[nodiscard]] constexpr DivMod32 divmod(std::uint32_t n) const noexcept
                {
                    const std::uint32_t q = div(n);
                    return DivMod32{q, n - q * divisor_};
                }

            private:
                /** @brief The positive runtime divisor. */
                std::uint32_t divisor_ = 1u;

                /** @brief Precomputed Granlund-Montgomery multiplier. */
                std::uint32_t multiplier_ = 1u;

                /** @brief First post-multiply shift (`0` for `d == 1`, `1` otherwise). */
                std::uint8_t shift1_ = 0u;

                /** @brief Second post-multiply shift (`max(ceil(log2(d)) - 1, 0)`). */
                std::uint8_t shift2_ = 0u;
        };

        /**
         * @brief Precomputes Granlund-Montgomery constants for unsigned 64-bit division by a
         *        positive runtime divisor.
         * @see modules/foundation/launch/README.md
         */
        class FastDivisor64
        {
            public:
                /** @brief Builds the identity divisor (`d = 1`). */
                constexpr FastDivisor64() noexcept = default;

                /**
                 * @brief Precomputes multiplier and shifts for @p divisor.
                 * @throws std::invalid_argument When @p divisor is zero.
                 */
                explicit constexpr FastDivisor64(std::uint64_t divisor)
                    : divisor_(divisor)
                {
                    if (divisor == 0ULL)
                        throw std::invalid_argument("FastDivisor64: divisor must be positive.");

                    const unsigned s = Detail::ceil_log2_u64(divisor);
                    const std::uint64_t hi =
                        (s == 64u) ? (std::uint64_t{0} - divisor)
                                   : ((std::uint64_t{1} << s) - divisor);
                    multiplier_ = Detail::udiv_hi64(hi, divisor) + 1ULL;
                    shift1_ = s > 0u ? 1u : 0u;
                    shift2_ = s > 1u ? static_cast<std::uint8_t>(s - 1u) : 0u;
                }

                /** @brief Returns the positive divisor stored by this instance. */
                [[nodiscard]] constexpr std::uint64_t divisor() const noexcept { return divisor_; }

                /** @brief Returns `n / divisor()` without hardware integer division. */
                [[nodiscard]] constexpr std::uint64_t div(std::uint64_t n) const noexcept
                {
                    const std::uint64_t t = Detail::mul_hi_u64(multiplier_, n);
                    return (t + ((n - t) >> shift1_)) >> shift2_;
                }

                /** @brief Returns `{n / divisor(), n % divisor()}` in four integer operations. */
                [[nodiscard]] constexpr DivMod64 divmod(std::uint64_t n) const noexcept
                {
                    const std::uint64_t q = div(n);
                    return DivMod64{q, n - q * divisor_};
                }

            private:
                /** @brief The positive runtime divisor. */
                std::uint64_t divisor_ = 1ULL;

                /** @brief Precomputed Granlund-Montgomery multiplier. */
                std::uint64_t multiplier_ = 1ULL;

                /** @brief First post-multiply shift (`0` for `d == 1`, `1` otherwise). */
                std::uint8_t shift1_ = 0u;

                /** @brief Second post-multiply shift (`max(ceil(log2(d)) - 1, 0)`). */
                std::uint8_t shift2_ = 0u;
        };
    } // namespace Launch
} // namespace SushiBLAS
