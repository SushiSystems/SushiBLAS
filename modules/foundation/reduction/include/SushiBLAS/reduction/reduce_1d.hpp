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
#include <algorithm>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        /**
         * @brief Holds the ceiling on the number of per-work-group partials.
         * @see modules/foundation/reduction/README.md
         */
        inline constexpr std::size_t K_MAX_GROUPS = 256;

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
         * @brief Returns how many partials a two-stage reduction over n elements produces on p.
         * @return The partial count, or 0 to request the single-pass shape.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline std::size_t planned_partials(const Device::Profile& p,
                                                          std::size_t n) noexcept
        {
            if (n == 0)
                return 0;
            if (p.is_cpu && n < K_CPU_TWO_STAGE_MIN_ELEMENTS)
                return 0;

            const std::size_t local = group_width(p);
            const std::size_t covering = (n + local - 1) / local;
            const std::size_t resident = p.compute_units * Device::K_WAVES_PER_COMPUTE_UNIT;

            const std::size_t groups = std::min({covering, resident, K_MAX_GROUPS});

            // One group has nothing to fold across, so it takes the single-pass shape.
            return groups > 1 ? groups : 0;
        }

        /**
         * @brief Returns the geometry to launch with, given the scratch actually available.
         * @param scratch_capacity Partials the caller's scratch buffer can hold.
         * @return The plan; Plan::sequential is true when there is no stage two.
         * @see modules/foundation/reduction/README.md
         */
        [[nodiscard]] inline Plan plan(const Device::Profile& p, std::size_t n,
                                       std::size_t scratch_capacity) noexcept
        {
            const std::size_t wanted = std::min(planned_partials(p, n), scratch_capacity);
            if (wanted < 2)
                return Plan{0, 1};
            return Plan{wanted, group_width(p)};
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
                 * @brief Folds one value into the running sum, tracking what was lost.
                 * @see modules/foundation/reduction/README.md
                 */
                void accumulate(T x) noexcept
                {
                    const T t = sum_ + x;

                    // The correction changes only while the total t is finite.
                    if (sycl::isfinite(t))
                    {
                        if (sycl::fabs(sum_) >= sycl::fabs(x))
                            comp_ += (sum_ - t) + x;
                        else
                            comp_ += (x - t) + sum_;
                    }

                    sum_ = t;
                }

                /**
                 * @brief Multiplies the running total and its correction by factor.
                 * @param factor Exact when it is a power of two.
                 * @see modules/foundation/reduction/README.md
                 */
                void rescale(T factor) noexcept
                {
                    sum_ *= factor;
                    comp_ *= factor;
                }

                /**
                 * @brief Returns the sum with its accumulated correction applied.
                 * @return `sum + compensation`, or the running total alone when it is not finite.
                 */
                [[nodiscard]] T value() const noexcept
                {
                    return sycl::isfinite(sum_) ? T(sum_ + comp_) : sum_;
                }

            private:
                /** @brief Holds the running total, as plain summation would compute it. */
                T sum_ = T(0);

                /** @brief Holds everything @ref sum_ has rounded away so far. */
                T comp_ = T(0);
        };

        /**
         * @brief Holds a running Euclidean norm that cannot overflow or underflow on the way.
         * @see modules/foundation/reduction/README.md
         */
        template<typename T>
        class ScaledSumOfSquares
        {
            public:
                /**
                 * @brief Returns the smallest value the scale may take: the smallest positive
                 *        normal value.
                 * @see modules/foundation/reduction/README.md
                 */
                [[nodiscard]] static T min_scale() noexcept
                {
                    return std::numeric_limits<T>::min();
                }

                /**
                 * @brief Returns the largest value the scale may take: the reciprocal of min_scale.
                 * @see modules/foundation/reduction/README.md
                 */
                [[nodiscard]] static T max_scale() noexcept
                {
                    return T(1) / std::numeric_limits<T>::min();
                }

                /** @brief Returns the value an empty norm has. */
                [[nodiscard]] static constexpr T identity() noexcept
                {
                    return T(0);
                }

                /**
                 * @brief Combines two finished partial norms with hypot.
                 * @see modules/foundation/reduction/README.md
                 */
                [[nodiscard]] static T combine(T a, T b) noexcept
                {
                    return sycl::hypot(a, b);
                }

                /**
                 * @brief Folds one raw element or finished partial norm into the running norm.
                 * @see modules/foundation/reduction/README.md
                 */
                void accumulate(T x) noexcept
                {
                    const T a = sycl::fabs(x);

                    // An exact zero contributes nothing and skips climb_to.
                    if (a == T(0))
                        return;

                    // The scale climbs only when a leaves the current binade.
                    if (a >= hi_)
                        climb_to(a);

                    // climb_to's bounds keep a * inv_scale_ in range.
                    const T m = a * inv_scale_;
                    ssq_.accumulate(m * m);
                }

                /**
                 * @brief Returns the norm folded so far.
                 * @return `scale * sqrt(sum-of-relative-squares)`.
                 */
                [[nodiscard]] T value() const noexcept
                {
                    return scale_ * sycl::sqrt(ssq_.value());
                }

            private:
                /**
                 * @brief Raises the scale to the power of two at or below a, clamped to
                 *        [min_scale, max_scale], and rescales the total already folded to match.
                 * @pre a is above zero, at or above hi_, and not a NaN.
                 * @see modules/foundation/reduction/README.md
                 */
                void climb_to(T a) noexcept
                {
                    const T ceiling = max_scale();

                    // Both bounds are powers of two, so the clamped value keeps next in range.
                    T clamped = a;
                    if (clamped < min_scale())
                        clamped = min_scale();
                    if (clamped > ceiling)
                        clamped = ceiling;

                    const T next = sycl::ldexp(T(1), sycl::ilogb(clamped));
                    const T inv_next = T(1) / next;

                    // On the first value folded shrink is zero, which clears the empty sum.
                    const T shrink = scale_ * inv_next;
                    ssq_.rescale(shrink * shrink);

                    scale_ = next;
                    inv_scale_ = inv_next;

                    // hi_ is the next binade, 2 * next, and infinity at the ceiling.
                    hi_ = (next < ceiling) ? (next + next) : (next * T(4));
                }

                /** @brief Holds the power of two every folded value is expressed relative to. */
                T scale_ = T(0);

                /** @brief Holds `1 / scale_`, exact because @ref scale_ is a power of two. */
                T inv_scale_ = T(0);

                /** @brief Holds `2 * scale_`: the magnitude at which the scale must climb. */
                T hi_ = T(0);

                /** @brief Holds the compensated sum of `(x / scale_)^2` over everything folded. */
                CompensatedSum<T> ssq_{};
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
                const bool shuffles = std::is_arithmetic<W>::value && lanes > 1 &&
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

                if constexpr (std::is_arithmetic<W>::value)
                {
                    if (sg.get_group_linear_id() != 0)
                        return;
                    const std::size_t l = sg.get_local_linear_id();
                    W value = tile[l];
                    for (std::size_t offset = lanes / 2; offset > 0; offset >>= 1)
                    {
                        const W other = sycl::shift_group_left(sg, value, offset);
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

            Accum<W> acc;
            for (std::size_t i = walk.first; i < walk.end; i += walk.step)
                SUSHIBLAS_INLINE_CALL acc.accumulate(term(i));

            tile[item.get_local_id(0)] = acc.value();

            sycl::group_barrier(item.get_group());

            Ending::template end<Accum, W>(item, local, tile, finish);
        }

        /**
         * @brief Reduces indices `[0..n)` to `*out` as `finalize(fold(read(i)), n)` in a given geometry.
         * @pre geometry.sequential(), or partials holds geometry.groups values and geometry.local
         *      is a power of two the device accepts as a work-group size.
         * @param read Callable `(std::size_t i) -> W`, the input of element i.
         * @param finalize Callable `(W value, std::size_t n)`, applied once; converted to Out on store.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Out,
                 typename Read, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce_indexed(
            sycl::queue& queue, const Plan& geometry, std::size_t n, Read read, Out* out,
            W* partials, Finalize finalize, const std::vector<sycl::event>& deps)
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

            const sycl::event staged = queue.submit([&](sycl::handler& h)
            {
                h.depends_on(deps);

                sycl::local_accessor<W, 1> tile(sycl::range<1>(local), h);

                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * local),
                                                 sycl::range<1>(local)),
                               [=](sycl::nd_item<1> it)
                {
                    // Work-item g owns indices g, g + stride, g + 2*stride, stride being groups * local.
                    const LaneWalk walk{it.get_global_id(0), n, groups * local};
                    const std::size_t group = it.get_group(0);
                    group_fold<Accum, W>(it, local, tile, walk, read,
                                         [&](W folded) { partials[group] = folded; });
                });
            });

            Device::SubmittedEvents submitted{std::vector<sycl::event>{staged}};
            submitted.append(queue.submit([&](sycl::handler& h)
            {
                h.depends_on(staged);
                h.single_task([=]()
                {
                    // Stage two folds the partials in ascending index order.
                    Accum<W> acc;
                    for (std::size_t g = 0; g < groups; ++g)
                        acc.accumulate(partials[g]);
                    SUSHIBLAS_INLINE_CALL *out = static_cast<Out>(finalize(acc.value(), n));
                });
            }));
            return submitted;
        }

        /**
         * @brief Reduces indices `[0..n)` to `*out` in the geometry the queue's device plans.
         * @param partials Scratch for one W per work-group; may be null when partial_capacity is zero.
         * @return The events of every kernel submitted: one for the sequential shape, two for the staged one.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename W, typename Out,
                 typename Read, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce_indexed(
            sycl::queue& queue, std::size_t n, Read read, Out* out, W* partials,
            std::size_t partial_capacity, Finalize finalize,
            const std::vector<sycl::event>& deps)
        {
            return reduce_indexed<Accum>(queue,
                                         plan(Device::profile_for(queue), n, partial_capacity),
                                         n, read, out, partials, finalize, deps);
        }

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
            const std::vector<sycl::event>& deps)
        {
            using W = AccumulationOf<A>;

            return reduce_indexed<Accum>(queue, geometry, n,
                [=](std::size_t i) { return static_cast<W>(transform(in[i])); },
                out, partials, finalize, deps);
        }

        /**
         * @brief Reduces `in[0..n)` to `*out` in the geometry the queue's device plans.
         * @param partials Scratch for one AccumulationOf<A> per work-group; may be null when
         *        partial_capacity is zero.
         * @return The events of every kernel submitted: one for the sequential shape, two for the staged one.
         * @see modules/foundation/reduction/README.md
         */
        template<template<typename> class Accum, typename T, typename A,
                 typename Transform, typename Finalize>
        [[nodiscard]] Device::SubmittedEvents reduce(
            sycl::queue& queue, const T* in, A* out, std::size_t n, AccumulationOf<A>* partials,
            std::size_t partial_capacity, Transform transform, Finalize finalize,
            const std::vector<sycl::event>& deps)
        {
            return reduce<Accum>(queue, plan(Device::profile_for(queue), n, partial_capacity),
                                 in, out, n, partials, transform, finalize, deps);
        }

    } // namespace Reduce
} // namespace SushiBLAS
