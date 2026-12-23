/**************************************************************************/
/* reduce_1d.hpp                                                          */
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
 * @file reduce_1d.hpp
 * @brief Declares the deterministic whole-tensor reduction and the accumulators it folds with.
 * @author Mustafa Garip
 */

#pragma once

#include <limits>
#include <vector>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <utility>
#include <algorithm>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        /**
         * @brief Holds how many accumulators one lane feeds in turn.
         * @see modules/foundation/reduction/README.md
         */
        inline constexpr std::size_t K_LANE_ACCUMULATORS = 4;

        /**
         * @brief Holds how many terms a compensated sum adds plainly before one compensated step.
         * @see modules/foundation/reduction/README.md
         */
        inline constexpr unsigned K_COMPENSATION_BLOCK = 8;

        /**
         * @brief Holds the scratch slots, of at least one byte each, the completion counter takes.
         * @see modules/foundation/reduction/README.md
         */
        inline constexpr std::size_t K_COUNTER_SLOTS =
            sizeof(std::uint32_t) + alignof(std::uint32_t) - 1;

        /**
         * @brief Holds the element count at which a CPU switches from one pass to two.
         * @see modules/foundation/reduction/README.md
         */
        inline constexpr std::size_t K_CPU_TWO_STAGE_MIN_ELEMENTS = 16384;

        /**
         * @brief Names the type a reduction over T accumulates in: FLOAT32 for HALF, T otherwise.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        using Accumulation = Kernels::AccumulatorOf<T>;

        /** @brief Names `Accumulation<T>::type`, the accumulation type itself. */
        template<typename T>
        using AccumulationOf = Kernels::Accumulator<T>;

        namespace Detail
        {
            /** @brief Returns whether x is a NaN; an integer never is. */
            template<typename R>
            [[nodiscard]] inline bool is_nan([[maybe_unused]] R x) noexcept
            {
                if constexpr (std::is_integral_v<R>)
                    return false;
                else
                    return sycl::isnan(x);
            }

            /** @brief Names the unsigned integer as wide as the arithmetic type R. */
            template<typename R>
            using BitsOf = std::conditional_t<
                sizeof(R) == 8, std::uint64_t,
                std::conditional_t<sizeof(R) == 4, std::uint32_t, std::uint16_t>>;

            /** @brief Returns the bits of x with its sign cleared: the bits of |x|. */
            template<typename R>
            [[nodiscard]] inline BitsOf<R> magnitude_bits(R x) noexcept
            {
                using Bits = BitsOf<R>;
                static_assert(sizeof(Bits) == sizeof(R), "The bits of a value are as wide as it.");
                constexpr Bits K_SIGN = static_cast<Bits>(Bits{1} << (8 * sizeof(Bits) - 1));
                return static_cast<Bits>(sycl::bit_cast<Bits>(x) & static_cast<Bits>(~K_SIGN));
            }

            /** @brief Returns 2^e in T, exact for an exponent of a normal T. */
            template<typename T>
            [[nodiscard]] constexpr T power_of_two(int e) noexcept
            {
                T value = T(1);
                for (; e > 0; --e)
                    value *= T(2);
                for (; e < 0; ++e)
                    value *= T(0.5);
                return value;
            }

            /** @brief Returns floor(v / 2) for a signed v. */
            [[nodiscard]] constexpr int floor_half(int v) noexcept
            {
                return v >= 0 ? v / 2 : -((1 - v) / 2);
            }

            /** @brief Returns ceil(v / 2) for a signed v. */
            [[nodiscard]] constexpr int ceil_half(int v) noexcept
            {
                return -floor_half(-v);
            }
        } // namespace Detail

        /**
         * @brief Reports whether Accum folds values of W through the accumulator contract.
         * @tparam Accum A class template instantiated on W.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename = void>
        struct is_accumulator : std::false_type
        {

        };

        /**
         * @brief Holds true when Accum<W> has identity(), a static combine(a, b), accumulate(x)
         *        and value(), each in W.
         */
        template<template<typename> class Accum, typename W>
        struct is_accumulator<Accum, W, std::void_t<
            decltype(Accum<W>{}),
            decltype(Accum<W>::identity()),
            decltype(Accum<W>::combine(std::declval<W>(), std::declval<W>())),
            decltype(std::declval<Accum<W>&>().accumulate(std::declval<W>())),
            decltype(std::declval<const Accum<W>&>().value())>>
            : std::bool_constant<
                  std::is_convertible_v<decltype(Accum<W>::identity()), W> &&
                  std::is_convertible_v<decltype(Accum<W>::combine(std::declval<W>(),
                                                                   std::declval<W>())), W> &&
                  std::is_convertible_v<decltype(std::declval<const Accum<W>&>().value()), W>>
        {

        };

        /** @brief Holds is_accumulator's answer for Accum over W. */
        template<template<typename> class Accum, typename W>
        inline constexpr bool is_accumulator_v = is_accumulator<Accum, W>::value;

        /**
         * @struct Plan
         * @brief Holds the launch geometry of one reduction.
         */
        struct Plan
        {
            /**
             * @brief Holds the work-groups in stage one, or 0 for the single-pass shape.
             * @see modules/foundation/reduction/README.md
             */
            std::size_t groups = 0;

            /** @brief Holds the work-items per work-group; always a power of two. */
            std::size_t local = 1;

            /** @brief Returns true when this plan is the single-pass sequential shape. */
            [[nodiscard]] bool sequential() const noexcept
            {
                return groups == 0;
            }
        };

        /**
         * @brief Returns the largest power of two not exceeding v, and never zero.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline constexpr std::size_t floor_pow2(std::size_t v) noexcept
        {
            std::size_t p = 1;
            while (p * 2 <= v)
                p *= 2;
            return p;
        }

        /**
         * @brief Returns the work-group width stage one uses on @p p.
         * @param p The target device's profile.
         * @return A power-of-two work-group size the device will accept.
         */
        [[nodiscard]] inline std::size_t group_width(const Device::Profile& p) noexcept
        {
            return floor_pow2(std::min(Device::work_group_size(p), p.max_work_group_size));
        }

        /**
         * @brief Returns how many work-groups a staged reduction over n elements launches on p.
         * @return The group count, as many as the device holds resident, or 0 for the single pass.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline std::size_t planned_groups(const Device::Profile& p,
                                                        std::size_t n) noexcept
        {
            if (n == 0)
                return 0;
            if (p.is_cpu && n < K_CPU_TWO_STAGE_MIN_ELEMENTS)
                return 0;

            const std::size_t local = group_width(p);
            const std::size_t covering = (n + local - 1) / local;
            const std::size_t resident = p.compute_units * Device::K_WAVES_PER_COMPUTE_UNIT;
            const std::size_t groups = std::min(covering, resident);

            // One group has nothing to fold across, so it takes the single-pass shape.
            return groups > 1 ? groups : 0;
        }

        /**
         * @brief Returns the scratch slots a staged reduction over n elements needs on p: one
         *        partial per group and the completion counter.
         * @return The slot count, or 0 to request the single-pass shape.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline std::size_t planned_partials(const Device::Profile& p,
                                                          std::size_t n) noexcept
        {
            const std::size_t groups = planned_groups(p, n);
            return groups > 0 ? groups + K_COUNTER_SLOTS : 0;
        }

        /**
         * @brief Returns the geometry to launch with, given the scratch actually available.
         * @param scratch_capacity Slots of the partial type the caller's scratch buffer holds.
         * @return The plan; Plan::sequential is true when there is no staged fold.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline Plan plan(const Device::Profile& p, std::size_t n,
                                       std::size_t scratch_capacity) noexcept
        {
            if (scratch_capacity < K_COUNTER_SLOTS)
                return Plan{0, 1};
            const std::size_t wanted =
                std::min(planned_groups(p, n), scratch_capacity - K_COUNTER_SLOTS);
            if (wanted < 2)
                return Plan{0, 1};
            return Plan{wanted, group_width(p)};
        }

        /**
         * @brief Returns the completion counter a staged fold of groups partials keeps behind them.
         * @pre partials holds groups values and K_COUNTER_SLOTS more slots.
         * @see modules/foundation/reduction/README.md
         */
        template<typename W>
        [[nodiscard]] inline std::uint32_t* completion_counter(W* partials,
                                                               std::size_t groups) noexcept
        {
            const std::uintptr_t end = reinterpret_cast<std::uintptr_t>(partials + groups);
            const std::uintptr_t align = alignof(std::uint32_t);
            return reinterpret_cast<std::uint32_t*>((end + align - 1) / align * align);
        }

        /**
         * @brief Holds a running sum that carries Neumaier's correction term.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        class CompensatedSum
        {
            public:
                /** @brief Returns the value an empty sum has. */
                [[nodiscard]] static constexpr T identity() noexcept
                {
                    return T(0);
                }

                /**
                 * @brief Combines two finished sums.
                 * @return `a + b`.
                 */
                [[nodiscard]] static T combine(T a, T b) noexcept
                {
                    return a + b;
                }

                /**
                 * @brief Adds one value to the open block, and folds the block into the running
                 *        sum by one compensated step once it holds K_COMPENSATION_BLOCK values.
                 * @see modules/foundation/reduction/README.md
                 */
                void accumulate(T x) noexcept
                {
                    block_ += x;
                    if (++pending_ == K_COMPENSATION_BLOCK)
                        close_block();
                }

                /**
                 * @brief Returns the sum with the open block folded in and the correction applied.
                 * @return `sum + compensation`, or the running total alone when it is not finite.
                 */
                [[nodiscard]] T value() const noexcept
                {
                    CompensatedSum closed = *this;
                    closed.close_block();
                    return sycl::isfinite(closed.sum_) ? T(closed.sum_ + closed.comp_) : closed.sum_;
                }

            private:
                /**
                 * @brief Folds the open block into the running sum, tracking what was lost.
                 * @see modules/foundation/reduction/README.md
                 */
                void close_block() noexcept
                {
                    const T t = sum_ + block_;

                    // The correction changes only while the total t is finite.
                    if (sycl::isfinite(t))
                    {
                        if (sycl::fabs(sum_) >= sycl::fabs(block_))
                            comp_ += (sum_ - t) + block_;
                        else
                            comp_ += (block_ - t) + sum_;
                    }

                    sum_ = t;
                    block_ = T(0);
                    pending_ = 0;
                }

                /** @brief Holds the plain sum of the values added since the last block closed. */
                T block_ = T(0);

                /** @brief Holds how many values the open block holds. */
                unsigned pending_ = 0;

                /** @brief Holds the running total, as plain summation would compute it. */
                T sum_ = T(0);

                /** @brief Holds everything @ref sum_ has rounded away so far. */
                T comp_ = T(0);
        };

        /**
         * @brief Holds a running Euclidean norm that cannot overflow or underflow on the way, as
         *        Blue's three sums of squares at fixed power-of-two scales.
         * @tparam T float or double.
         * @see docs/architecture/FIXED_ORDER_FOLD.md
         */
        template<typename T>
        class ScaledSumOfSquares
        {
            static_assert(std::is_floating_point_v<T>, "Blue's constants are drawn for IEEE T.");

            public:
                /** @brief Holds Blue's tsml: magnitudes below it are summed scaled up. */
                static constexpr T K_SMALL_THRESHOLD = Detail::power_of_two<T>(
                    Detail::ceil_half(std::numeric_limits<T>::min_exponent - 1));

                /** @brief Holds Blue's tbig: magnitudes above it are summed scaled down. */
                static constexpr T K_BIG_THRESHOLD = Detail::power_of_two<T>(Detail::floor_half(
                    std::numeric_limits<T>::max_exponent - std::numeric_limits<T>::digits + 1));

                /** @brief Holds Blue's ssml, the factor a small magnitude is scaled up by. */
                static constexpr T K_SMALL_SCALE = Detail::power_of_two<T>(-Detail::floor_half(
                    std::numeric_limits<T>::min_exponent - std::numeric_limits<T>::digits));

                /** @brief Holds Blue's sbig, the factor a big magnitude is scaled down by. */
                static constexpr T K_BIG_SCALE = Detail::power_of_two<T>(-Detail::ceil_half(
                    std::numeric_limits<T>::max_exponent + std::numeric_limits<T>::digits - 1));

                /** @brief Returns the value an empty norm has. */
                [[nodiscard]] static constexpr T identity() noexcept
                {
                    return T(0);
                }

                /**
                 * @brief Combines two finished partial norms with hypot.
                 * @see docs/architecture/FIXED_ORDER_FOLD.md
                 */
                [[nodiscard]] static T combine(T a, T b) noexcept
                {
                    return sycl::hypot(a, b);
                }

                /**
                 * @brief Folds one raw element or finished partial norm into the sum its
                 *        magnitude's range names: below K_SMALL_THRESHOLD, above K_BIG_THRESHOLD
                 *        or between.
                 * @see docs/architecture/FIXED_ORDER_FOLD.md
                 */
                void accumulate(T x) noexcept
                {
                    using Bits = Detail::BitsOf<T>;
                    constexpr T small_threshold = K_SMALL_THRESHOLD;
                    constexpr T big_threshold = K_BIG_THRESHOLD;
                    const Bits key = Detail::magnitude_bits(x);
                    const T a = sycl::bit_cast<T>(key);

                    // A NaN's bits exceed every finite key, so a NaN reaches the big sum.
                    if (key > sycl::bit_cast<Bits>(big_threshold))
                    {
                        const T s = a * K_BIG_SCALE;
                        big_ += s * s;
                    }
                    else if (key < sycl::bit_cast<Bits>(small_threshold))
                    {
                        const T s = a * K_SMALL_SCALE;
                        small_ += s * s;
                    }
                    else
                        middle_.accumulate(a * a);
                }

                /**
                 * @brief Returns the norm folded so far, its three sums joined as dnrm2 joins them.
                 * @see docs/architecture/FIXED_ORDER_FOLD.md
                 */
                [[nodiscard]] T value() const noexcept
                {
                    const T middle = middle_.value();
                    const bool has_middle = middle > T(0) || sycl::isnan(middle);

                    // A NaN or an infinity in the big sum compares unequal to zero.
                    if (big_ != T(0))
                    {
                        const T big =
                            has_middle ? big_ + (middle * K_BIG_SCALE) * K_BIG_SCALE : big_;
                        return sycl::sqrt(big) / K_BIG_SCALE;
                    }
                    if (small_ > T(0) && has_middle)
                    {
                        const T root_middle = sycl::sqrt(middle);
                        const T root_small = sycl::sqrt(small_) / K_SMALL_SCALE;

                        // A NaN middle fails the test and lands in high, as dnrm2 places it.
                        const bool small_is_higher = root_small > root_middle;
                        const T low = small_is_higher ? root_middle : root_small;
                        const T high = small_is_higher ? root_small : root_middle;
                        const T ratio = low / high;
                        return sycl::sqrt(high * high * (T(1) + ratio * ratio));
                    }
                    if (small_ > T(0))
                        return sycl::sqrt(small_) / K_SMALL_SCALE;
                    return sycl::sqrt(middle);
                }

            private:
                /** @brief Holds the sum of (|x| * K_SMALL_SCALE)^2 over the small magnitudes. */
                T small_ = T(0);

                /** @brief Holds the compensated sum of x^2 over the middle magnitudes. */
                CompensatedSum<T> middle_{};

                /** @brief Holds the sum of (|x| * K_BIG_SCALE)^2 over the big magnitudes. */
                T big_ = T(0);
        };

        /**
         * @brief Holds a running product, folded in the same fixed order as CompensatedSum.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        class RunningProduct
        {
            public:
                /** @brief Returns the value an empty product has. */
                [[nodiscard]] static constexpr T identity() noexcept
                {
                    return T(1);
                }

                /**
                 * @brief Combines two finished products.
                 * @param a The left partial.
                 * @param b The right partial.
                 * @return `a * b`.
                 */
                [[nodiscard]] static T combine(T a, T b) noexcept
                {
                    return a * b;
                }

                /**
                 * @brief Folds one value into the running product.
                 * @param x The value to multiply in.
                 */
                void accumulate(T x) noexcept
                {
                    prod_ *= x;
                }

                /**
                 * @brief Returns the product so far.
                 * @return The running product.
                 */
                [[nodiscard]] T value() const noexcept
                {
                    return prod_;
                }

            private:
                /** @brief Holds the running product. */
                T prod_ = T(1);
        };

        /**
         * @brief Holds a running maximum that turns into NaN once any NaN is folded.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        class NaNPropagatingMax
        {
            public:
                /**
                 * @brief Returns the value an empty maximum has: -infinity, or lowest() when T
                 *        has no infinity.
                 */
                [[nodiscard]] static T identity() noexcept
                {
                    if constexpr (std::numeric_limits<T>::has_infinity)
                        return -std::numeric_limits<T>::infinity();
                    else
                        return std::numeric_limits<T>::lowest();
                }

                /**
                 * @brief Combines two finished maximums, in either order with the same result.
                 * @return NaN when either side is NaN, +0 over -0, otherwise the greater value.
                 */
                [[nodiscard]] static T combine(T a, T b) noexcept
                {
                    if (sycl::isnan(a))
                        return a;
                    if (sycl::isnan(b))
                        return b;
                    if (a == b)
                        return sycl::signbit(a) ? b : a;
                    return a < b ? b : a;
                }

                /** @brief Folds one value into the running maximum. */
                void accumulate(T x) noexcept
                {
                    best_ = combine(best_, x);
                }

                /** @brief Returns the maximum so far, NaN if a NaN was folded, or identity(). */
                [[nodiscard]] T value() const noexcept
                {
                    return best_;
                }

            private:
                /** @brief The greater value folded so far, or the first NaN met. */
                T best_ = identity();
        };

        /**
         * @brief Holds a running minimum that turns into NaN once any NaN is folded.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        class NaNPropagatingMin
        {
            public:
                /**
                 * @brief Returns the value an empty minimum has: +infinity, or max() when T has
                 *        no infinity.
                 */
                [[nodiscard]] static T identity() noexcept
                {
                    if constexpr (std::numeric_limits<T>::has_infinity)
                        return std::numeric_limits<T>::infinity();
                    else
                        return std::numeric_limits<T>::max();
                }

                /**
                 * @brief Combines two finished minimums, in either order with the same result.
                 * @return NaN when either side is NaN, -0 over +0, otherwise the smaller value.
                 */
                [[nodiscard]] static T combine(T a, T b) noexcept
                {
                    if (sycl::isnan(a))
                        return a;
                    if (sycl::isnan(b))
                        return b;
                    if (a == b)
                        return sycl::signbit(a) ? a : b;
                    return b < a ? b : a;
                }

                /** @brief Folds one value into the running minimum. */
                void accumulate(T x) noexcept
                {
                    best_ = combine(best_, x);
                }

                /** @brief Returns the minimum so far, NaN if a NaN was folded, or identity(). */
                [[nodiscard]] T value() const noexcept
                {
                    return best_;
                }

            private:
                /** @brief The smaller value folded so far, or the first NaN met. */
                T best_ = identity();
        };

        /**
         * @brief Holds a running sum folded by plain `+=`, with no correction term.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        class PlainSum
        {
            public:
                /** @brief Returns the value an empty sum has. */
                [[nodiscard]] static constexpr T identity() noexcept
                {
                    return T(0);
                }

                /**
                 * @brief Combines two finished sums.
                 * @param a The left partial.
                 * @param b The right partial.
                 * @return `a + b`.
                 */
                [[nodiscard]] static constexpr T combine(T a, T b) noexcept
                {
                    return a + b;
                }

                /**
                 * @brief Folds one value into the running sum.
                 * @param x The value to add.
                 */
                void accumulate(T x) noexcept
                {
                    sum_ += x;
                }

                /**
                 * @brief Returns the sum so far.
                 * @return The running total.
                 */
                [[nodiscard]] T value() const noexcept
                {
                    return sum_;
                }

            private:
                /** @brief Holds the running total. */
                T sum_ = T(0);
        };

        /**
         * @struct SumPair
         * @brief Pairs two running sums that one fold carries side by side.
         */
        template<typename T>
        struct SumPair
        {
            /** @brief Holds the first sum. */
            T first;

            /** @brief Holds the second sum. */
            T second;
        };

        /**
         * @brief Holds two running sums folded by plain `+=`, each as PlainSum folds it.
         * @tparam P A SumPair type.
         * @see modules/foundation/reduction/README.md
         */
        template<typename P>
        class PlainPairSum
        {
            public:
                /** @brief Returns the value an empty pair of sums has. */
                [[nodiscard]] static constexpr P identity() noexcept
                {
                    return P{decltype(P::first)(0), decltype(P::second)(0)};
                }

                /**
                 * @brief Combines two finished pairs, component by component.
                 * @return `{a.first + b.first, a.second + b.second}`.
                 */
                [[nodiscard]] static constexpr P combine(P a, P b) noexcept
                {
                    return P{a.first + b.first, a.second + b.second};
                }

                /** @brief Folds one pair into the running sums, the first component first. */
                void accumulate(P x) noexcept
                {
                    sum_.first += x.first;
                    sum_.second += x.second;
                }

                /** @brief Returns the pair of sums so far. */
                [[nodiscard]] P value() const noexcept
                {
                    return sum_;
                }

            private:
                /** @brief Holds the two running totals. */
                P sum_ = identity();
        };

        /**
         * @brief Holds a running maximum that skips every NaN, as `sycl::fmax` does.
         * @tparam T A floating type.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        class NaNIgnoringMax
        {
            public:
                /** @brief Returns the value an empty maximum has: -infinity. */
                [[nodiscard]] static T identity() noexcept
                {
                    return -std::numeric_limits<T>::infinity();
                }

                /**
                 * @brief Combines two finished maximums with `sycl::fmax`.
                 * @return The greater value, the other side when one is NaN.
                 */
                [[nodiscard]] static T combine(T a, T b) noexcept
                {
                    return sycl::fmax(a, b);
                }

                /** @brief Folds one value into the running maximum. */
                void accumulate(T x) noexcept
                {
                    best_ = combine(best_, x);
                }

                /** @brief Returns the maximum so far, or identity() if only NaNs were folded. */
                [[nodiscard]] T value() const noexcept
                {
                    return best_;
                }

            private:
                /** @brief Holds the greater value folded so far. */
                T best_ = identity();
        };

        /**
         * @brief Names PlainSum over an integer type, whose addition is exact.
         * @tparam T An integral type; a floating type is refused.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        using ExactSum = PlainSum<std::enable_if_t<std::is_integral_v<T>, T>>;

        /**
         * @brief Holds a complex running sum as two CompensatedSum, one per component.
         * @tparam C A std::complex type.
         * @see modules/foundation/reduction/README.md
         */
        template<typename C>
        class CompensatedComplexSum
        {
            public:
                /** @brief Returns the value an empty sum has. */
                [[nodiscard]] static C identity() noexcept
                {
                    return C(0);
                }

                /**
                 * @brief Combines two finished sums.
                 * @return `a + b`.
                 */
                [[nodiscard]] static C combine(C a, C b) noexcept
                {
                    return a + b;
                }

                /**
                 * @brief Folds one value into the running sum, component by component.
                 * @param x The value to add.
                 */
                void accumulate(C x) noexcept
                {
                    re_.accumulate(x.real());
                    im_.accumulate(x.imag());
                }

                /** @brief Returns the sum with both corrections applied. */
                [[nodiscard]] C value() const noexcept
                {
                    return C(re_.value(), im_.value());
                }

            private:
                /** @brief Holds the real component. */
                CompensatedSum<typename C::value_type> re_{};

                /** @brief Holds the imaginary component. */
                CompensatedSum<typename C::value_type> im_{};
        };

        /**
         * @struct IndexedValue
         * @brief Pairs a value with the index it was read from.
         */
        template<typename R>
        struct IndexedValue
        {
            /** @brief Holds the value compared. */
            R value;

            /** @brief Holds the element index, or -1 for the empty candidate. */
            std::int64_t index;
        };

        /**
         * @brief Holds the running (value, index) maximum under the iamax reference kernel's
         *        NaN rule.
         * @tparam P An IndexedValue type.
         * @see modules/foundation/reduction/README.md
         */
        template<typename P>
        class RunningArgMax
        {
            public:
                /** @brief Returns the empty candidate, which every real candidate beats. */
                [[nodiscard]] static P identity() noexcept
                {
                    return P{std::numeric_limits<decltype(P::value)>::lowest(), -1};
                }

                /**
                 * @brief Returns the winner of two candidates under a total order.
                 * @return A NaN at index 0 first, then the larger value, then the lower index;
                 *         a NaN elsewhere beats only the empty candidate.
                 * @see modules/foundation/reduction/README.md
                 */
                [[nodiscard]] static P combine(P a, P b) noexcept
                {
                    if (a.index < 0)
                        return b;
                    if (b.index < 0)
                        return a;

                    const bool a_nan = Detail::is_nan(a.value);
                    const bool b_nan = Detail::is_nan(b.value);

                    if (a_nan && a.index == 0)
                        return a;
                    if (b_nan && b.index == 0)
                        return b;
                    if (a_nan != b_nan)
                        return a_nan ? b : a;
                    if (!a_nan)
                    {
                        if (a.value > b.value)
                            return a;
                        if (b.value > a.value)
                            return b;
                    }
                    return a.index < b.index ? a : b;
                }

                /**
                 * @brief Folds one candidate into the running maximum.
                 * @param x The candidate to consider.
                 */
                void accumulate(P x) noexcept
                {
                    best_ = combine(best_, x);
                }

                /**
                 * @brief Folds a candidate whose index exceeds every index folded so far, by a
                 *        strict comparison and one NaN test.
                 * @pre x.index is above every index folded before; index 0 is folded by this fold.
                 * @see modules/foundation/reduction/README.md
                 */
                void accumulate_ascending(P x) noexcept
                {
                    const bool take = Detail::is_nan(x.value)
                                          ? x.index == 0
                                          : (best_.index < 0 || x.value > best_.value);
                    if (take)
                        best_ = x;
                }

                /** @brief Returns the winning candidate, or identity() if nothing was folded. */
                [[nodiscard]] P value() const noexcept
                {
                    return best_;
                }

            private:
                /** @brief Holds the winning candidate so far. */
                P best_ = identity();
        };

        /**
         * @brief Holds the running (value, index) minimum under the NaN rule RunningArgMax uses.
         * @tparam P An IndexedValue type.
         * @see modules/foundation/reduction/README.md
         */
        template<typename P>
        class RunningArgMin
        {
            public:
                /** @brief Returns the empty candidate, which every real candidate beats. */
                [[nodiscard]] static P identity() noexcept
                {
                    return P{std::numeric_limits<decltype(P::value)>::max(), -1};
                }

                /**
                 * @brief Returns the winner of two candidates under a total order.
                 * @return A NaN at index 0 first, then the smaller value, then the lower index;
                 *         a NaN elsewhere beats only the empty candidate.
                 * @see modules/foundation/reduction/README.md
                 */
                [[nodiscard]] static P combine(P a, P b) noexcept
                {
                    if (a.index < 0)
                        return b;
                    if (b.index < 0)
                        return a;

                    const bool a_nan = Detail::is_nan(a.value);
                    const bool b_nan = Detail::is_nan(b.value);

                    if (a_nan && a.index == 0)
                        return a;
                    if (b_nan && b.index == 0)
                        return b;
                    if (a_nan != b_nan)
                        return a_nan ? b : a;
                    if (!a_nan)
                    {
                        if (a.value < b.value)
                            return a;
                        if (b.value < a.value)
                            return b;
                    }
                    return a.index < b.index ? a : b;
                }

                /** @brief Folds one candidate into the running minimum. */
                void accumulate(P x) noexcept
                {
                    best_ = combine(best_, x);
                }

                /**
                 * @brief Folds a candidate whose index exceeds every index folded so far, by a
                 *        strict comparison and one NaN test.
                 * @pre x.index is above every index folded before; index 0 is folded by this fold.
                 * @see modules/foundation/reduction/README.md
                 */
                void accumulate_ascending(P x) noexcept
                {
                    const bool take = Detail::is_nan(x.value)
                                          ? x.index == 0
                                          : (best_.index < 0 || x.value < best_.value);
                    if (take)
                        best_ = x;
                }

                /** @brief Returns the winning candidate, or identity() if nothing was folded. */
                [[nodiscard]] P value() const noexcept
                {
                    return best_;
                }

            private:
                /** @brief Holds the winning candidate so far. */
                P best_ = identity();
        };

        /**
         * @brief Folds a work-group's local values by a fixed-order halving tree.
         * @pre Every item calls it; local is the group size, a power of two; a barrier precedes it.
         * @param step Callable `(lid, offset)` folding slot `lid + offset` into slot `lid`, for lid < offset.
         * @param last_offset The smallest offset folded; 1 folds down to slot 0.
         * @see modules/foundation/reduction/README.md
         */
        template<typename Step>
        SUSHIBLAS_ALWAYS_INLINE inline void group_halving_tree(const sycl::nd_item<1>& item,
                                                               std::size_t local, Step step,
                                                               std::size_t last_offset = 1)
        {
            const std::size_t lid = item.get_local_id(0);

            for (std::size_t offset = local / 2; offset >= last_offset; offset >>= 1)
            {
                if (lid < offset)
                    SUSHIBLAS_INLINE_CALL step(lid, offset);
                sycl::group_barrier(item.get_group());
            }
        }

        // Every Reduce accumulator meets the contract; ReferenceSum, Serial::Fold and the GraphPrimitives combiners stay outside it.
        static_assert(is_accumulator_v<CompensatedSum, float>);
        static_assert(is_accumulator_v<CompensatedSum, double>);
        static_assert(is_accumulator_v<ScaledSumOfSquares, float>);
        static_assert(is_accumulator_v<ScaledSumOfSquares, double>);
        static_assert(is_accumulator_v<RunningProduct, float>);
        static_assert(is_accumulator_v<RunningProduct, double>);
        static_assert(is_accumulator_v<NaNPropagatingMax, float>);
        static_assert(is_accumulator_v<NaNPropagatingMax, double>);
        static_assert(is_accumulator_v<NaNPropagatingMin, float>);
        static_assert(is_accumulator_v<NaNPropagatingMin, double>);
        static_assert(is_accumulator_v<PlainSum, float>);
        static_assert(is_accumulator_v<PlainSum, std::int64_t>);
        static_assert(is_accumulator_v<ExactSum, std::int64_t>);
        static_assert(is_accumulator_v<CompensatedComplexSum, std::complex<float>>);
        static_assert(is_accumulator_v<CompensatedComplexSum, std::complex<double>>);
        static_assert(is_accumulator_v<RunningArgMax, IndexedValue<float>>);
        static_assert(is_accumulator_v<RunningArgMax, IndexedValue<std::int64_t>>);
        static_assert(is_accumulator_v<RunningArgMin, IndexedValue<double>>);
        static_assert(is_accumulator_v<PlainPairSum, SumPair<float>>);
        static_assert(is_accumulator_v<PlainPairSum, SumPair<double>>);
        static_assert(is_accumulator_v<NaNIgnoringMax, float>);
        static_assert(is_accumulator_v<NaNIgnoringMax, double>);

        /**
         * @struct LaneWalk
         * @brief Holds the order one work-item visits its terms in: first, then first + step, below end.
         * @see modules/foundation/reduction/README.md
         */
        struct LaneWalk
        {
            /** @brief Holds the first index the work-item folds. */
            std::size_t first = 0;

            /** @brief Holds the index the walk stops before. */
            std::size_t end = 0;

            /** @brief Holds the distance between consecutive indices the work-item folds. */
            std::size_t step = 1;
        };

        namespace Detail
        {
            /** @brief Holds false: Accum has no step for ascending indices. */
            template<typename Acc, typename W, typename = void>
            struct has_ascending_step : std::false_type
            {

            };

            /** @brief Holds true: Acc has `accumulate_ascending(x)`. */
            template<typename Acc, typename W>
            struct has_ascending_step<Acc, W, std::void_t<
                decltype(std::declval<Acc&>().accumulate_ascending(std::declval<W>()))>>
                : std::true_type
            {

            };

            /** @brief Holds whether a term read folds its own lane, as Term::K_FOLDS_LANES says. */
            template<typename Term, typename = void>
            struct folds_own_lanes : std::false_type
            {

            };

            /** @brief Holds Term::K_FOLDS_LANES. */
            template<typename Term>
            struct folds_own_lanes<Term, std::void_t<decltype(Term::K_FOLDS_LANES)>>
                : std::bool_constant<Term::K_FOLDS_LANES>
            {

            };

            /** @brief Folds x, whose index ascends along the lane, by the accumulator's lane step. */
            template<typename Acc, typename W>
            SUSHIBLAS_ALWAYS_INLINE inline void lane_step(Acc& acc, W x) noexcept
            {
                if constexpr (has_ascending_step<Acc, W>::value)
                    acc.accumulate_ascending(x);
                else
                    acc.accumulate(x);
            }

            /** @brief Moves a value from lane l + offset to lane l of a sub-group, field by field. */
            template<typename W>
            struct LaneShuffle
            {
                /** @brief Holds whether W moves between lanes as arithmetic values. */
                static constexpr bool K_AVAILABLE = std::is_arithmetic<W>::value;

                /** @brief Returns the value of lane l + offset. */
                static W left(const sycl::sub_group& sg, W v, std::size_t offset)
                {
                    return sycl::shift_group_left(sg, v, offset);
                }
            };

            /** @brief Moves an IndexedValue as its value and its index, two arithmetic values. */
            template<typename R>
            struct LaneShuffle<IndexedValue<R>>
            {
                /** @brief Holds whether R moves between lanes as an arithmetic value. */
                static constexpr bool K_AVAILABLE = std::is_arithmetic<R>::value;

                /** @brief Returns the candidate of lane l + offset. */
                static IndexedValue<R> left(const sycl::sub_group& sg, IndexedValue<R> v,
                                            std::size_t offset)
                {
                    return IndexedValue<R>{sycl::shift_group_left(sg, v.value, offset),
                                           sycl::shift_group_left(sg, v.index, offset)};
                }
            };
        } // namespace Detail

        /**
         * @brief Folds the terms of one lane into K_LANE_ACCUMULATORS accumulators fed in turn,
         *        then merges them in index order with combine.
         * @param term Callable `(std::size_t i) -> W`, the term at index i.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Term>
        SUSHIBLAS_ALWAYS_INLINE inline W fold_lane(const LaneWalk& walk, const Term& term)
        {
            static_assert(K_LANE_ACCUMULATORS == 4, "fold_lane unrolls four accumulators.");

            Accum<W> a0;
            Accum<W> a1;
            Accum<W> a2;
            Accum<W> a3;
            const std::size_t step = walk.step;
            const std::size_t trailing = (K_LANE_ACCUMULATORS - 1) * step;
            std::size_t i = walk.first;

            // Term k of the lane goes to accumulator k % 4, the ragged end included.
            if (walk.end > trailing)
            {
                for (; i < walk.end - trailing; i += K_LANE_ACCUMULATORS * step)
                {
                    SUSHIBLAS_INLINE_CALL Detail::lane_step(a0, term(i));
                    SUSHIBLAS_INLINE_CALL Detail::lane_step(a1, term(i + step));
                    SUSHIBLAS_INLINE_CALL Detail::lane_step(a2, term(i + 2 * step));
                    SUSHIBLAS_INLINE_CALL Detail::lane_step(a3, term(i + trailing));
                }
            }
            if (i < walk.end)
                SUSHIBLAS_INLINE_CALL Detail::lane_step(a0, term(i));
            if (i + step < walk.end)
                SUSHIBLAS_INLINE_CALL Detail::lane_step(a1, term(i + step));
            if (i + 2 * step < walk.end)
                SUSHIBLAS_INLINE_CALL Detail::lane_step(a2, term(i + 2 * step));

            return Accum<W>::combine(
                Accum<W>::combine(Accum<W>::combine(a0.value(), a1.value()), a2.value()),
                a3.value());
        }

        /**
         * @struct HalvingTreeEnding
         * @brief Ends a group fold by the halving tree down to slot 0.
         * @see modules/foundation/reduction/README.md
         */
        struct HalvingTreeEnding
        {
            /**
             * @brief Combines the tile's local slots to slot 0 and calls finish(tile[0]) on local item 0.
             * @pre Every item calls it after a barrier; local is a power of two.
             */
            template<template<typename> class Accum, typename W, typename Tile, typename Finish>
            SUSHIBLAS_ALWAYS_INLINE static void end(const sycl::nd_item<1>& item, std::size_t local,
                                                    const Tile& tile, const Finish& finish)
            {
                group_halving_tree(item, local, [&](std::size_t slot, std::size_t offset)
                {
                    SUSHIBLAS_INLINE_CALL tile[slot] = Accum<W>::combine(tile[slot], tile[slot + offset]);
                });

                if (item.get_local_id(0) == 0)
                    SUSHIBLAS_INLINE_CALL finish(tile[0]);
            }
        };

        /**
         * @struct HalvingTreeToAllEnding
         * @brief Ends a group fold by the halving tree down to slot 0 and hands slot 0 to every item.
         * @see modules/foundation/reduction/README.md
         */
        struct HalvingTreeToAllEnding
        {
            /**
             * @brief Combines the tile's local slots to slot 0 and calls finish(tile[0]) on every item.
             * @pre Every item calls it after a barrier; local is a power of two.
             */
            template<template<typename> class Accum, typename W, typename Tile, typename Finish>
            SUSHIBLAS_ALWAYS_INLINE static void end(const sycl::nd_item<1>& item, std::size_t local,
                                                    const Tile& tile, const Finish& finish)
            {
                group_halving_tree(item, local, [&](std::size_t slot, std::size_t offset)
                {
                    SUSHIBLAS_INLINE_CALL tile[slot] = Accum<W>::combine(tile[slot], tile[slot + offset]);
                });

                // The tree's last level ends in a barrier, so every item sees the final slot 0.
                SUSHIBLAS_INLINE_CALL finish(tile[0]);
            }
        };

        /**
         * @struct SubGroupTailEnding
         * @brief Ends a group fold by the halving tree down to one sub-group, then shuffles in sub-group 0.
         * @see modules/foundation/reduction/README.md
         */
        struct SubGroupTailEnding
        {
            /**
             * @brief Takes the tree to the sub-group width and the last levels by shuffles, lane l
             *        combining lane l + offset; falls back to the full tree when no shuffle fits.
             * @pre Every item calls it after a barrier; local is a power of two.
             */
            template<template<typename> class Accum, typename W, typename Tile, typename Finish>
            SUSHIBLAS_ALWAYS_INLINE static void end(const sycl::nd_item<1>& item, std::size_t local,
                                                    const Tile& tile, const Finish& finish)
            {
                const sycl::sub_group sg = item.get_sub_group();
                const std::size_t lanes = sg.get_max_local_range()[0];
                const bool shuffles = Detail::LaneShuffle<W>::K_AVAILABLE && lanes > 1 &&
                                      (lanes & (lanes - 1)) == 0 && local >= lanes;
                const std::size_t floor = shuffles ? lanes : std::size_t{1};

                group_halving_tree(item, local, [&](std::size_t slot, std::size_t offset)
                {
                    SUSHIBLAS_INLINE_CALL tile[slot] = Accum<W>::combine(tile[slot], tile[slot + offset]);
                }, floor);

                if (!shuffles)
                {
                    if (item.get_local_id(0) == 0)
                        SUSHIBLAS_INLINE_CALL finish(tile[0]);
                    return;
                }

                if constexpr (Detail::LaneShuffle<W>::K_AVAILABLE)
                {
                    if (sg.get_group_linear_id() != 0)
                        return;
                    const std::size_t l = sg.get_local_linear_id();
                    W value = tile[l];
                    for (std::size_t offset = lanes / 2; offset > 0; offset >>= 1)
                    {
                        const W other = Detail::LaneShuffle<W>::left(sg, value, offset);
                        if (l < offset)
                            value = Accum<W>::combine(value, other);
                    }
                    if (l == 0)
                        SUSHIBLAS_INLINE_CALL finish(value);
                }
            }
        };

        /**
         * @brief Folds a work-group to one value and hands it to finish on the items Ending names.
         * @pre Every item calls it; local is the group size, a power of two; tile holds local values of W.
         * @tparam Ending HalvingTreeEnding, HalvingTreeToAllEnding or SubGroupTailEnding.
         * @param term Callable `(std::size_t i) -> W`, the term at index i.
         * @param finish Callable `(W folded)`: on local item 0, or on every item for HalvingTreeToAllEnding.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Ending = HalvingTreeEnding,
                 typename Tile, typename Term, typename Finish>
        SUSHIBLAS_ALWAYS_INLINE inline void group_fold(const sycl::nd_item<1>& item,
                                                       std::size_t local, const Tile& tile,
                                                       const LaneWalk& walk, const Term& term,
                                                       const Finish& finish)
        {
            static_assert(is_accumulator_v<Accum, W>,
                          "group_fold needs an accumulator with identity(), a static combine(a, b), "
                          "accumulate(x) and value().");

            if constexpr (Detail::folds_own_lanes<Term>::value)
                tile[item.get_local_id(0)] = term.template fold_lane<Accum, W>(walk);
            else
                tile[item.get_local_id(0)] = fold_lane<Accum, W>(walk, term);

            sycl::group_barrier(item.get_group());

            Ending::template end<Accum, W>(item, local, tile, finish);
        }

        /**
         * @enum StagedFold
         * @brief Names how a staged reduction folds its partials.
         */
        enum class StagedFold : std::uint8_t
        {
            OneLaunch, /**< The last group to finish folds them, in the same kernel. */
            TwoLaunch  /**< A second kernel folds them. */
        };

        /**
         * @brief Returns the staged fold a device with the given fence and atomic capabilities takes.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline constexpr StagedFold staged_fold_for(bool acquire_release_fences,
                                                                  bool device_scope_fences,
                                                                  bool device_scope_atomics) noexcept
        {
            return acquire_release_fences && device_scope_fences && device_scope_atomics
                       ? StagedFold::OneLaunch
                       : StagedFold::TwoLaunch;
        }

        /**
         * @brief Returns the staged fold a device with @p profile takes, read from the cached
         *        device-scope fold capability.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline constexpr StagedFold staged_fold_for(
            const Device::Profile& profile) noexcept
        {
            return profile.supports_device_scope_fold ? StagedFold::OneLaunch
                                                      : StagedFold::TwoLaunch;
        }

        /**
         * @brief Returns the staged fold @p device takes, read from its cached Device::Profile.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline StagedFold staged_fold_of(const sycl::device& device)
        {
            return staged_fold_for(Device::profile_for(device));
        }

        /**
         * @struct CounterReady
         * @brief Holds the completion counter a one-launch fold uses and the commands it waits on.
         */
        struct CounterReady
        {
            /** @brief Holds the counter cell, zero when the fold kernel starts. */
            std::uint32_t* cell = nullptr;

            /** @brief Holds the events the fold kernel depends on. */
            std::vector<sycl::event> after;

            /** @brief Holds the commands submitted to make the cell zero, in submission order. */
            std::vector<sycl::event> submitted;
        };

        /**
         * @struct FoldCounter
         * @brief Names where a one-launch fold keeps its completion counter: a cell the caller
         *        keeps zero, or, with none, the scratch slots behind the partials, zeroed by a memset.
         * @see modules/foundation/reduction/README.md
         */
        struct FoldCounter
        {
            /** @brief Holds a device cell that is zero on entry, or null for the memset. */
            std::uint32_t* cell = nullptr;

            /**
             * @brief Returns the counter the fold over groups partials uses, submitting the memset
             *        when no cell was given.
             * @pre With no cell, partials holds groups values and K_COUNTER_SLOTS more slots.
             */
            template<typename W>
            [[nodiscard]] CounterReady prepare(sycl::queue& queue, W* partials, std::size_t groups,
                                               const std::vector<sycl::event>& deps) const
            {
                if (cell != nullptr)
                    return CounterReady{cell, deps, {}};

                std::uint32_t* const tail = completion_counter(partials, groups);
                const sycl::event zeroed = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.memset(tail, 0, sizeof(std::uint32_t));
                });
                return CounterReady{tail, {zeroed}, {zeroed}};
            }
        };

        /**
         * @brief Reduces indices `[0..n)` to `*out` in a given geometry, folding the partials of
         *        the staged shape the way fold names.
         * @pre The precondition of reduce_indexed; partials needs no counter slots when counter
         *      has a cell; StagedFold::OneLaunch only where staged_fold_of gives it.
         * @param counter The one-launch fold's counter; the folding item stores zero back.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Out,
                 typename Read, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce_staged(
            sycl::queue& queue, StagedFold fold, const Plan& geometry, std::size_t n, Read read,
            Out* out, W* partials, Finalize finalize, const std::vector<sycl::event>& deps,
            const FoldCounter& counter = {})
        {
            if (geometry.sequential())
            {
                // The single-pass shape is one task walking the input in order.
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.single_task([=]()
                    {
                        Accum<W> acc;
                        for (std::size_t i = 0; i < n; ++i)
                            SUSHIBLAS_INLINE_CALL acc.accumulate(read(i));
                        SUSHIBLAS_INLINE_CALL *out = static_cast<Out>(finalize(acc.value(), n));
                    });
                });
            }

            const std::size_t groups = geometry.groups;
            const std::size_t local = geometry.local;

            if (fold == StagedFold::TwoLaunch)
            {
                const sycl::event staged = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);

                    sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);

                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * local),
                                                     sycl::range<1>(local)),
                                   [=](sycl::nd_item<1> it)
                    {
                        const LaneWalk walk{it.get_global_id(0), n, groups * local};
                        const std::size_t group = it.get_group(0);
                        group_fold<Accum, W, SubGroupTailEnding>(it, local, tile, walk, read,
                            [&](W partial) { partials[group] = partial; });
                    });
                });

                const sycl::event folded = queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(staged);

                    sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);

                    h.parallel_for(sycl::nd_range<1>(sycl::range<1>(local),
                                                     sycl::range<1>(local)),
                                   [=](sycl::nd_item<1> it)
                    {
                        // Fold the partials in the same fixed stride-and-tree order as OneLaunch.
                        const LaneWalk tail_walk{it.get_local_id(0), groups, local};
                        group_fold<Accum, W, SubGroupTailEnding>(
                            it, local, tile, tail_walk,
                            [=](std::size_t g) { return partials[g]; },
                            [&](W total)
                            {
                                SUSHIBLAS_INLINE_CALL *out = static_cast<Out>(finalize(total, n));
                            });
                    });
                });

                return Device::SubmittedEvents{std::vector<sycl::event>{staged, folded}};
            }

            const CounterReady ready = counter.prepare(queue, partials, groups, deps);
            std::uint32_t* const cell = ready.cell;

            const sycl::event folded = queue.submit([&](sycl::handler& h)
            {
                h.depends_on(ready.after);

                sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);
                sycl::local_accessor<int, 1> is_last_flag(sycl::range<1>(1), h);

                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * local),
                                                 sycl::range<1>(local)),
                               [=](sycl::nd_item<1> it)
                {
                    // Work-item g owns indices g, g + stride, g + 2*stride, stride being groups * local.
                    const LaneWalk walk{it.get_global_id(0), n, groups * local};
                    const std::size_t group = it.get_group(0);
                    group_fold<Accum, W, SubGroupTailEnding>(it, local, tile, walk, read,
                        [&](W partial)
                    {
                        partials[group] = partial;

                        // The release fence orders the partial before the ticket; see modules/foundation/reduction/README.md.
                        sycl::atomic_fence(sycl::memory_order::release, sycl::memory_scope::device);
                        sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                         sycl::memory_scope::device,
                                         sycl::access::address_space::global_space>
                            ticket(*cell);
                        const bool last =
                            (ticket.fetch_add(1u) + 1u == static_cast<std::uint32_t>(groups));
                        if (last)
                            ticket.store(0u);
                        is_last_flag[0] = last ? 1 : 0;
                    });

                    sycl::group_barrier(it.get_group());
                    if (is_last_flag[0] == 0)
                        return;

                    // Every thread of the last work-group acquires the partials and folds in parallel.
                    sycl::atomic_fence(sycl::memory_order::acquire, sycl::memory_scope::device);
                    const LaneWalk tail_walk{it.get_local_id(0), groups, local};
                    group_fold<Accum, W, SubGroupTailEnding>(
                        it, local, tile, tail_walk,
                        [=](std::size_t g) { return partials[g]; },
                        [&](W total)
                        {
                            SUSHIBLAS_INLINE_CALL *out = static_cast<Out>(finalize(total, n));
                        });
                });
            });

            std::vector<sycl::event> submitted = ready.submitted;
            submitted.push_back(folded);
            return Device::SubmittedEvents{std::move(submitted)};
        }

        /**
         * @brief Reduces `[0..n)` to `*out` in a given geometry and the queue device's staged fold.
         * @pre geometry.sequential(), or partials holds geometry.groups + K_COUNTER_SLOTS values
         *      and geometry.local is a power of two the device accepts as a work-group size.
         * @param read Callable `(std::size_t i) -> W`, the input of element i.
         * @param finalize Callable `(W value, std::size_t n)`, applied once; converted to Out on store.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Out,
                 typename Read, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce_indexed(
            sycl::queue& queue, const Plan& geometry, std::size_t n, Read read, Out* out,
            W* partials, Finalize finalize, const std::vector<sycl::event>& deps,
            const FoldCounter& counter = {})
        {
            return reduce_staged<Accum>(queue, staged_fold_for(Device::profile_for(queue)),
                                        geometry, n, read, out, partials, finalize, deps, counter);
        }

        /**
         * @brief Reduces indices `[0..n)` to `*out` in the geometry the queue's device plans.
         * @param partials Scratch of planned_partials slots; may be null when partial_capacity is zero.
         * @return The events submitted: one task for the sequential shape; else two kernels under
         *         TwoLaunch, or one, after a counter reset when counter has no cell.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Out,
                 typename Read, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce_indexed(
            sycl::queue& queue, std::size_t n, Read read, Out* out, W* partials,
            std::size_t partial_capacity, Finalize finalize,
            const std::vector<sycl::event>& deps, const FoldCounter& counter = {})
        {
            return reduce_indexed<Accum>(queue,
                                         plan(Device::profile_for(queue), n, partial_capacity),
                                         n, read, out, partials, finalize, deps, counter);
        }

        /**
         * @brief Reads contiguous 128-bit blocks of @p T into four lane accumulators.
         * @tparam T Contiguous element type with `Launch::K_VECTOR_WIDTH<T> > 1`.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T, int V = Launch::K_VECTOR_WIDTH<T>>
        struct ContiguousBlockReader
        {
            /** @brief Returns whether @p in of @p n elements qualifies for 128-bit loads on @p p. */
            [[nodiscard]] static bool eligible(const Device::Profile& p, const T* in,
                                               std::size_t n) noexcept
            {
                if constexpr (V <= 1)
                {
                    static_cast<void>(p);
                    static_cast<void>(in);
                    static_cast<void>(n);
                    return false;
                }
                else
                {
                    return Device::vector_width(p, sizeof(T)) > 1 &&
                           Launch::is_vector_aligned(in) &&
                           n >= static_cast<std::size_t>(V);
                }
            }

            /** @brief Folds lane @p gid's 128-bit blocks and ragged tail into one W partial. */
            template<template<typename> class Accum, typename W, typename Transform>
            SUSHIBLAS_ALWAYS_INLINE static W fold_lane(const T* in, std::size_t n,
                                                       std::size_t gid, std::size_t stride,
                                                       const Transform& transform)
            {
                static_assert(K_LANE_ACCUMULATORS == 4, "ContiguousBlockReader uses four accumulators.");
                Accum<W> a0;
                Accum<W> a1;
                Accum<W> a2;
                Accum<W> a3;

                const std::size_t vec_count = n / static_cast<std::size_t>(V);
                const std::size_t tail_start = vec_count * static_cast<std::size_t>(V);

                for (std::size_t v = gid; v < vec_count; v += stride)
                {
                    const sycl::vec<T, V> block = Launch::Detail::load_wide<T, V>(in, v);
                    if constexpr (V == 2)
                    {
                        SUSHIBLAS_INLINE_CALL Detail::lane_step(a0, static_cast<W>(transform(block[0])));
                        SUSHIBLAS_INLINE_CALL Detail::lane_step(a1, static_cast<W>(transform(block[1])));
                    }
                    else if constexpr (V == 4)
                    {
                        SUSHIBLAS_INLINE_CALL Detail::lane_step(a0, static_cast<W>(transform(block[0])));
                        SUSHIBLAS_INLINE_CALL Detail::lane_step(a1, static_cast<W>(transform(block[1])));
                        SUSHIBLAS_INLINE_CALL Detail::lane_step(a2, static_cast<W>(transform(block[2])));
                        SUSHIBLAS_INLINE_CALL Detail::lane_step(a3, static_cast<W>(transform(block[3])));
                    }
                    else
                    {
                        for (int k = 0; k < V; k += 4)
                        {
                            SUSHIBLAS_INLINE_CALL Detail::lane_step(
                                a0, static_cast<W>(transform(block[k])));
                            SUSHIBLAS_INLINE_CALL Detail::lane_step(
                                a1, static_cast<W>(transform(block[k + 1])));
                            SUSHIBLAS_INLINE_CALL Detail::lane_step(
                                a2, static_cast<W>(transform(block[k + 2])));
                            SUSHIBLAS_INLINE_CALL Detail::lane_step(
                                a3, static_cast<W>(transform(block[k + 3])));
                        }
                    }
                }

                if (gid < n - tail_start)
                    SUSHIBLAS_INLINE_CALL Detail::lane_step(
                        a0, static_cast<W>(transform(in[tail_start + gid])));

                return Accum<W>::combine(
                    Accum<W>::combine(Accum<W>::combine(a0.value(), a1.value()), a2.value()),
                    a3.value());
            }
        };

        /**
         * @brief Reduces `in[0..n)` to `*out` as `finalize(fold(transform(in[i])), n)` in a given geometry.
         * @pre The precondition of the geometry form of reduce_indexed.
         * @param transform Callable `(T) -> A`, applied to each element before the fold.
         * @param finalize Callable `(AccumulationOf<A> value, std::size_t n)`, applied once.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename T, typename A,
                 typename Transform, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce(
            sycl::queue& queue, const Plan& geometry, const T* in, A* out, std::size_t n,
            AccumulationOf<A>* partials, Transform transform, Finalize finalize,
            const std::vector<sycl::event>& deps, const FoldCounter& counter = {})
        {
            using W = AccumulationOf<A>;

            if constexpr (Launch::K_VECTOR_WIDTH<T> > 1)
            {
                const Device::Profile& profile = Device::profile_for(queue);
                if (!geometry.sequential() && ContiguousBlockReader<T>::eligible(profile, in, n))
                {
                    const StagedFold fold = staged_fold_for(profile);
                    const std::size_t groups = geometry.groups;
                    const std::size_t local = geometry.local;
                    const std::size_t total_lanes = groups * local;

                    if (fold == StagedFold::TwoLaunch)
                    {
                        const sycl::event staged = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);
                            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(total_lanes),
                                                             sycl::range<1>(local)),
                                           [=](sycl::nd_item<1> it)
                            {
                                tile[it.get_local_id(0)] =
                                    ContiguousBlockReader<T>::template fold_lane<Accum, W>(
                                        in, n, it.get_global_id(0), total_lanes, transform);
                                sycl::group_barrier(it.get_group());
                                const std::size_t group = it.get_group(0);
                                SubGroupTailEnding::template end<Accum, W>(
                                    it, local, tile, [&](W partial) { partials[group] = partial; });
                            });
                        });

                        const sycl::event folded = queue.submit([&](sycl::handler& h)
                        {
                            h.depends_on(staged);
                            sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);
                            h.parallel_for(sycl::nd_range<1>(sycl::range<1>(local),
                                                             sycl::range<1>(local)),
                                           [=](sycl::nd_item<1> it)
                            {
                                const LaneWalk tail_walk{it.get_local_id(0), groups, local};
                                group_fold<Accum, W, SubGroupTailEnding>(
                                    it, local, tile, tail_walk,
                                    [=](std::size_t g) { return partials[g]; },
                                    [&](W total)
                                    {
                                        SUSHIBLAS_INLINE_CALL *out =
                                            static_cast<A>(finalize(total, n));
                                    });
                            });
                        });
                        return Device::SubmittedEvents{std::vector<sycl::event>{staged, folded}};
                    }

                    const CounterReady ready = counter.prepare(queue, partials, groups, deps);
                    std::uint32_t* const cell = ready.cell;
                    const sycl::event folded = queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(ready.after);
                        sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);
                        sycl::local_accessor<int, 1> is_last_flag(sycl::range<1>(1), h);
                        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(total_lanes),
                                                         sycl::range<1>(local)),
                                       [=](sycl::nd_item<1> it)
                        {
                            tile[it.get_local_id(0)] =
                                ContiguousBlockReader<T>::template fold_lane<Accum, W>(
                                    in, n, it.get_global_id(0), total_lanes, transform);
                            sycl::group_barrier(it.get_group());
                            const std::size_t group = it.get_group(0);
                            SubGroupTailEnding::template end<Accum, W>(
                                it, local, tile, [&](W partial)
                            {
                                partials[group] = partial;
                                sycl::atomic_fence(sycl::memory_order::release,
                                                   sycl::memory_scope::device);
                                sycl::atomic_ref<std::uint32_t, sycl::memory_order::relaxed,
                                                 sycl::memory_scope::device,
                                                 sycl::access::address_space::global_space>
                                    ticket(*cell);
                                const bool last = (ticket.fetch_add(1u) + 1u ==
                                                   static_cast<std::uint32_t>(groups));
                                if (last)
                                    ticket.store(0u);
                                is_last_flag[0] = last ? 1 : 0;
                            });

                            sycl::group_barrier(it.get_group());
                            if (is_last_flag[0] == 0)
                                return;

                            sycl::atomic_fence(sycl::memory_order::acquire,
                                               sycl::memory_scope::device);
                            const LaneWalk tail_walk{it.get_local_id(0), groups, local};
                            group_fold<Accum, W, SubGroupTailEnding>(
                                it, local, tile, tail_walk,
                                [=](std::size_t g) { return partials[g]; },
                                [&](W total)
                                {
                                    SUSHIBLAS_INLINE_CALL *out = static_cast<A>(finalize(total, n));
                                });
                        });
                    });

                    std::vector<sycl::event> submitted = ready.submitted;
                    submitted.push_back(folded);
                    return Device::SubmittedEvents{std::move(submitted)};
                }
            }

            return reduce_indexed<Accum>(queue, geometry, n,
                [=](std::size_t i) { return static_cast<W>(transform(in[i])); },
                out, partials, finalize, deps, counter);
        }

        /**
         * @brief Reduces `in[0..n)` to `*out` in the geometry the queue's device plans.
         * @param partials Scratch of planned_partials slots of AccumulationOf<A>; may be null when
         *        partial_capacity is zero.
         * @return The events submitted: one task for the sequential shape; else two kernels under
         *         TwoLaunch, or one, after a counter reset when counter has no cell.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename T, typename A,
                 typename Transform, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce(
            sycl::queue& queue, const T* in, A* out, std::size_t n, AccumulationOf<A>* partials,
            std::size_t partial_capacity, Transform transform, Finalize finalize,
            const std::vector<sycl::event>& deps, const FoldCounter& counter = {})
        {
            return reduce<Accum>(queue, plan(Device::profile_for(queue), n, partial_capacity),
                                 in, out, n, partials, transform, finalize, deps, counter);
        }

    } // namespace Reduce
} // namespace SushiBLAS
