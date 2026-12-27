/**************************************************************************/
/* test_reduce_1d.cpp                                                     */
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
 * @file test_reduce_1d.cpp
 * @brief Tests the accumulators, the reduction plan and a reduction on the host device.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <type_traits>
#include <utility>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>

#include <SushiBLAS/reduction/reduce_1d.hpp>
#include "tolerance.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief The element count of the reductions run on the host device.
        constexpr std::size_t K_COUNT = 50000;

        /// @brief The sum of i % 7 over i below K_COUNT: 7142 whole cycles of 21, then 0+1+2+3+4+5.
        constexpr float K_EXACT_SUM = 149997.0f;

        /// @brief The number of partial sums the host-device reductions may use.
        constexpr std::size_t K_PARTIALS = 64;

        /// @brief The number of rounded operations on the longest path of a scaled sum of squares.
        constexpr std::size_t K_SQUARES_ROUNDINGS = 2;

        /// @brief Returns a CPU profile with the given unit count and group limit.
        static Device::Profile cpu_with(std::size_t units, std::size_t max_group)
        {
            Device::Profile profile;
            profile.is_cpu = true;
            profile.compute_units = units;
            profile.max_work_group_size = max_group;
            return profile;
        }

        /// @brief Returns the compensated sum of big, then count terms of small, then minus big.
        static float compensated_sum_around(float big, float small, std::size_t count)
        {
            Reduce::CompensatedSum<float> sum;
            sum.accumulate(big);
            for (std::size_t i = 0; i < count; ++i)
            {
                sum.accumulate(small);
            }
            sum.accumulate(-big);
            return sum.value();
        }

        /// @brief Returns the value an accumulator holds after it takes every term in order.
        template <typename Accumulator, typename Term>
        static auto fold(std::initializer_list<Term> terms)
        {
            Accumulator accumulator;
            for (const Term& term : terms)
            {
                accumulator.accumulate(term);
            }
            return accumulator.value();
        }

        /// @brief Returns the values i % 7 for i below K_COUNT.
        static std::vector<float> cycle_of_seven()
        {
            std::vector<float> values(K_COUNT);
            for (std::size_t i = 0; i < K_COUNT; ++i)
            {
                values[i] = static_cast<float>(i % 7);
            }
            return values;
        }

        TEST(Small_Reduce1D, FloorPow2RoundsDownToAPowerOfTwo)
        {
            static_assert(Reduce::floor_pow2(1) == 1, "1 is 2^0.");
            static_assert(Reduce::floor_pow2(100) == 64, "100 rounds to 64.");

            EXPECT_EQ(Reduce::floor_pow2(256), std::size_t{256});
            EXPECT_EQ(Reduce::floor_pow2(0), std::size_t{1});
        }

        TEST(Small_Reduce1D, ACPUFoldsSmallInputsInOneTask)
        {
            const Device::Profile cpu = cpu_with(8, 8192);

            EXPECT_EQ(Reduce::planned_partials(cpu, 0), std::size_t{0});
            EXPECT_EQ(Reduce::planned_partials(cpu, Reduce::K_CPU_TWO_STAGE_MIN_ELEMENTS - 1),
                      std::size_t{0});
            EXPECT_TRUE(Reduce::plan(cpu, 100, K_PARTIALS).sequential());
        }

        TEST(Small_Reduce1D, APlanStaysWithinTheScratchBesideTheCounter)
        {
            const Device::Profile cpu = cpu_with(64, 64);
            const std::size_t n = std::size_t{1} << 22;

            EXPECT_EQ(Reduce::plan(cpu, n, 10 + Reduce::K_COUNTER_SLOTS).groups, std::size_t{10});
            EXPECT_TRUE(Reduce::plan(cpu, n, 1 + Reduce::K_COUNTER_SLOTS).sequential());
            EXPECT_TRUE(Reduce::plan(cpu, n, 1).sequential());
            EXPECT_EQ(Reduce::plan(cpu, n, 10 + Reduce::K_COUNTER_SLOTS).local,
                      Reduce::group_width(cpu));
        }

        TEST(Small_Reduce1D, APlanFillsEveryResidentGroupWithNoFixedCap)
        {
            Device::Profile gpu = cpu_with(200, 256);
            gpu.is_cpu = false;
            const std::size_t n = std::size_t{1} << 30;

            // 200 units hold K_WAVES_PER_COMPUTE_UNIT groups each: 1600 with today's 8, past the old cap of 256.
            EXPECT_EQ(Reduce::planned_groups(gpu, n), 200 * Device::K_WAVES_PER_COMPUTE_UNIT);
        }

        TEST(Small_Reduce1D, ADeviceWithDeviceScopeFencesAndAtomicsFoldsInOneLaunch)
        {
            static_assert(Reduce::staged_fold_for(true, true, true) == Reduce::StagedFold::OneLaunch,
                          "Every capability present gives one launch.");

            EXPECT_EQ(Reduce::staged_fold_for(true, true, true), Reduce::StagedFold::OneLaunch);
        }

        TEST(Small_Reduce1D, ADeviceWithoutDeviceScopeFencesFoldsInTwoLaunches)
        {
            EXPECT_EQ(Reduce::staged_fold_for(true, false, true), Reduce::StagedFold::TwoLaunch);
        }

        TEST(Small_Reduce1D, TheScratchHoldsEveryPartialAndTheCounter)
        {
            Device::Profile gpu = cpu_with(200, 256);
            gpu.is_cpu = false;
            const std::size_t n = std::size_t{1} << 30;

            EXPECT_EQ(Reduce::planned_partials(gpu, n),
                      Reduce::planned_groups(gpu, n) + Reduce::K_COUNTER_SLOTS);
        }

        TEST(Small_Reduce1D, CompensatedSumKeepsTheSmallTermsOfALargeSum)
        {
            // At most K_COMPENSATION_BLOCK - 1 small terms share the opening block with 1e8f.
            EXPECT_NEAR(compensated_sum_around(1.0e8f, 1.0f, 1000), 1000.0f,
                        static_cast<float>(Reduce::K_COMPENSATION_BLOCK));
        }

        TEST(Small_Reduce1D, CompensatedSumOfAnInfinityIsThatInfinity)
        {
            Reduce::CompensatedSum<double> sum;
            sum.accumulate(1.0);
            sum.accumulate(std::numeric_limits<double>::infinity());

            EXPECT_EQ(sum.value(), std::numeric_limits<double>::infinity());
        }

        /** @brief Holds the denominator every block-sum term is a multiple of: 1/16. */
        constexpr double K_TERM_UNIT = 16.0;

        /**
         * @brief Returns whether the compensated block sum of terms is within the documented
         *        bound of the exact sum: (K_COMPENSATION_BLOCK * u + 2 n u^2) * sum|x|, u = 2^-24.
         */
        static bool block_sum_within_bound(const std::vector<float>& terms)
        {
            Reduce::CompensatedSum<float> sum;
            std::int64_t exact_units = 0;
            double magnitude = 0.0;
            for (const float term : terms)
            {
                sum.accumulate(term);
                exact_units += static_cast<std::int64_t>(static_cast<double>(term) * K_TERM_UNIT);
                magnitude += std::fabs(static_cast<double>(term));
            }
            const double u = std::ldexp(1.0, -24);
            const double n = static_cast<double>(terms.size());
            const double bound = (Reduce::K_COMPENSATION_BLOCK * u + 2.0 * n * u * u) * magnitude;
            const double exact = static_cast<double>(exact_units) / K_TERM_UNIT;
            return std::fabs(static_cast<double>(sum.value()) - exact) <= bound;
        }

        /** @brief Returns 2^27, +k/16 and -2^27 repeated, so each large term cancels the last. */
        static std::vector<float> cancelling_terms()
        {
            std::vector<float> values;
            for (int k = 0; k < 300; ++k)
            {
                values.push_back(134217728.0f);
                values.push_back(static_cast<float>(k % 17) / 16.0f);
                values.push_back(-134217728.0f);
            }
            return values;
        }

        /** @brief Returns 2^27 and then 10000 terms of 1.0625. */
        static std::vector<float> small_run_after_large()
        {
            std::vector<float> values(10001, 1.0625f);
            values[0] = 134217728.0f;
            return values;
        }

        /** @brief Returns (-1)^i * (1 + (i % 29) / 16), with 2^24 at every hundredth term. */
        static std::vector<float> alternating_terms()
        {
            std::vector<float> values(5000);
            for (std::size_t i = 0; i < values.size(); ++i)
            {
                const float magnitude = (i % 100 == 0) ? 16777216.0f
                                                       : 1.0f + static_cast<float>(i % 29) / 16.0f;
                values[i] = (i % 2 == 0) ? magnitude : -magnitude;
            }
            return values;
        }

        TEST(Small_Reduce1D, ABlockSumOfCancellingLargeTermsMeetsTheBound)
        {
            EXPECT_TRUE(block_sum_within_bound(cancelling_terms()));
        }

        TEST(Small_Reduce1D, ABlockSumOfSmallTermsAfterALargeOneMeetsTheBound)
        {
            EXPECT_TRUE(block_sum_within_bound(small_run_after_large()));
        }

        TEST(Small_Reduce1D, ABlockSumOfAlternatingSignsMeetsTheBound)
        {
            EXPECT_TRUE(block_sum_within_bound(alternating_terms()));
        }

        TEST(Small_Reduce1D, ANaNInsideABlockMakesTheSumNaN)
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();

            EXPECT_TRUE(std::isnan((fold<Reduce::CompensatedSum<float>, float>(
                {1.0f, 2.0f, nan, 3.0f, 4.0f, 5.0f, 6.0f, 7.0f, 8.0f, 9.0f}))));
        }

        TEST(Small_Reduce1D, AnInfinityInsideAnOpenBlockIsTheSum)
        {
            const float inf = std::numeric_limits<float>::infinity();

            EXPECT_EQ((fold<Reduce::CompensatedSum<float>, float>({1.0f, inf, 3.0f})), inf);
        }

        TEST(Small_Reduce1D, OppositeInfinitiesInOneBlockGiveNaN)
        {
            const float inf = std::numeric_limits<float>::infinity();

            EXPECT_TRUE(std::isnan((fold<Reduce::CompensatedSum<float>, float>({inf, 1.0f, -inf}))));
        }

        /** @brief Returns the index fold_lane picks for the largest of values, walked from 0 by 1. */
        static std::int64_t lane_argmax(const std::vector<float>& values)
        {
            using Pair = Reduce::IndexedValue<float>;
            const Reduce::LaneWalk walk{0, values.size(), 1};
            return Reduce::fold_lane<Reduce::RunningArgMax, Pair>(walk, [&](std::size_t i)
            {
                return Pair{values[i], static_cast<std::int64_t>(i)};
            }).index;
        }

        TEST(Small_Reduce1D, ALaneArgMaxTakesANaNAtIndexZero)
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();

            EXPECT_EQ(lane_argmax({nan, 1.0f, 9.0f, 2.0f, 3.0f, 4.0f}), std::int64_t{0});
        }

        TEST(Small_Reduce1D, ALaneArgMaxSkipsANaNInTheMiddle)
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();

            EXPECT_EQ(lane_argmax({1.0f, 2.0f, nan, 3.0f, 0.0f, 2.5f}), std::int64_t{3});
        }

        TEST(Small_Reduce1D, ALaneArgMaxKeepsTheFirstOfATieAcrossAccumulators)
        {
            // Indices 2 and 5 fall to accumulators 2 and 1, so the merge decides the tie.
            EXPECT_EQ(lane_argmax({1.0f, 2.0f, 7.0f, 3.0f, 0.0f, 7.0f, 7.0f}), std::int64_t{2});
        }

        TEST(Small_Reduce1D, ALaneArgMaxOfEqualValuesIsIndexZero)
        {
            const float low = -std::numeric_limits<float>::infinity();

            EXPECT_EQ(lane_argmax({low, low, low, low, low, low, low}), std::int64_t{0});
        }

        TEST(Small_Reduce1D, ALaneArgMinTakesTheFirstSmallestValue)
        {
            using Pair = Reduce::IndexedValue<double>;
            const std::vector<double> values{4.0, -1.0, 3.0, 8.0, -1.0, 2.0};
            const Reduce::LaneWalk walk{0, values.size(), 1};

            EXPECT_EQ((Reduce::fold_lane<Reduce::RunningArgMin, Pair>(walk, [&](std::size_t i)
                      {
                          return Pair{values[i], static_cast<std::int64_t>(i)};
                      }).index),
                      std::int64_t{1});
        }

        /** @brief Returns the plain sum of a stride-3 lane fed to four slots in turn and merged as ((s0 + s1) + s2) + s3. */
        static float four_slot_lane_sum(const std::vector<float>& terms)
        {
            float slots[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            std::size_t k = 0;
            for (std::size_t i = 1; i < terms.size(); i += 3)
            {
                slots[k % 4] += terms[i];
                ++k;
            }
            return ((slots[0] + slots[1]) + slots[2]) + slots[3];
        }

        TEST(Small_Reduce1D, ALaneFeedsFourAccumulatorsInTurnAndMergesThemInIndexOrder)
        {
            const std::vector<float> terms = alternating_terms();
            const Reduce::LaneWalk walk{1, terms.size(), 3};

            EXPECT_EQ((Reduce::fold_lane<Reduce::PlainSum, float>(
                          walk, [&](std::size_t i) { return terms[i]; })),
                      four_slot_lane_sum(terms));
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresDoesNotOverflow)
        {
            Reduce::ScaledSumOfSquares<float> big;
            big.accumulate(3.0e30f);
            big.accumulate(4.0e30f);

            EXPECT_TRUE(TestSupport::is_within(
                TestSupport::measure_relative_error<float>(big.value(), 5.0e30, K_SQUARES_ROUNDINGS)));
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresDoesNotUnderflow)
        {
            Reduce::ScaledSumOfSquares<float> small;
            small.accumulate(3.0e-30f);
            small.accumulate(4.0e-30f);

            EXPECT_TRUE(TestSupport::is_within(
                TestSupport::measure_relative_error<float>(small.value(), 5.0e-30, K_SQUARES_ROUNDINGS)));
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresJoinsASmallMagnitudeToAMiddleOne)
        {
            // 3 x 2^-65 sits below the small threshold 2^-63 and 2^-63 at it; every step is exact.
            Reduce::ScaledSumOfSquares<float> norm;
            norm.accumulate(std::ldexp(3.0f, -65));
            norm.accumulate(std::ldexp(1.0f, -63));

            EXPECT_EQ(norm.value(), std::ldexp(5.0f, -65));
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresJoinsAMiddleMagnitudeToABigOne)
        {
            // 7 x 2^48 sits below the threshold 2^52 and 24 x 2^48 above it; each step is exact.
            Reduce::ScaledSumOfSquares<float> norm;
            norm.accumulate(std::ldexp(7.0f, 48));
            norm.accumulate(std::ldexp(24.0f, 48));

            EXPECT_EQ(norm.value(), std::ldexp(25.0f, 48));
        }

        /** @brief Expects the norm of one value to be its magnitude, at and beside each threshold. */
        template<typename T>
        void expect_one_value_to_have_its_magnitude_as_norm()
        {
            using Norm = Reduce::ScaledSumOfSquares<T>;
            using Limits = std::numeric_limits<T>;
            const T small = Norm::K_SMALL_THRESHOLD;
            const T big = Norm::K_BIG_THRESHOLD;

            for (const T magnitude :
                 {T(0), Limits::denorm_min(), Limits::min(), std::nextafter(small, T(0)), small,
                  T(1), big, std::nextafter(big, Limits::max()), Limits::max(), Limits::infinity()})
                for (const T value : {magnitude, -magnitude})
                {
                    Norm norm;
                    norm.accumulate(value);
                    EXPECT_EQ(norm.value(), magnitude) << "for " << value;
                }
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresOfOneFloatIsItsMagnitudeAtEveryThreshold)
        {
            expect_one_value_to_have_its_magnitude_as_norm<float>();
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresOfOneDoubleIsItsMagnitudeAtEveryThreshold)
        {
            expect_one_value_to_have_its_magnitude_as_norm<double>();
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresWithANaNIsNaN)
        {
            Reduce::ScaledSumOfSquares<double> norm;
            norm.accumulate(1.0);
            norm.accumulate(std::numeric_limits<double>::quiet_NaN());
            norm.accumulate(2.0);

            EXPECT_TRUE(std::isnan(norm.value()));
        }

        TEST(Small_Reduce1D, ScaledSumOfSquaresWithAnInfinityIsInfinity)
        {
            Reduce::ScaledSumOfSquares<double> norm;
            norm.accumulate(1.0);
            norm.accumulate(-std::numeric_limits<double>::infinity());

            EXPECT_EQ(norm.value(), std::numeric_limits<double>::infinity());
        }

        TEST(Small_Reduce1D, RunningProductMultipliesItsTerms)
        {
            EXPECT_EQ((fold<Reduce::RunningProduct<double>, double>({1.0, 2.0, 3.0, 4.0, 5.0})), 120.0);
        }

        TEST(Small_Reduce1D, ExactSumAddsItsIntegerTerms)
        {
            EXPECT_EQ((fold<Reduce::ExactSum<int64_t>, int64_t>({1, 2, 3, 4, 5})), int64_t{15});
        }

        TEST(Small_Reduce1D, CompensatedComplexSumAddsBothParts)
        {
            using Complex = std::complex<double>;

            EXPECT_EQ((fold<Reduce::CompensatedComplexSum<Complex>, Complex>(
                          {Complex(1, -1), Complex(2, -2), Complex(3, -3), Complex(4, -4),
                           Complex(5, -5)})),
                      Complex(15.0, -15.0));
        }

        TEST(Small_Reduce1D, AMaximumPropagatesANaN)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();

            EXPECT_TRUE(std::isnan(Reduce::NaNPropagatingMax<double>::combine(1.0, nan)));
        }

        TEST(Small_Reduce1D, AMinimumPropagatesANaN)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();

            EXPECT_TRUE(std::isnan(Reduce::NaNPropagatingMin<double>::combine(nan, 1.0)));
        }

        TEST(Small_Reduce1D, AMaximumOfSignedZerosIsThePositiveZero)
        {
            EXPECT_FALSE(std::signbit(Reduce::NaNPropagatingMax<double>::combine(-0.0, 0.0)));
        }

        TEST(Small_Reduce1D, AMinimumOfSignedZerosIsTheNegativeZero)
        {
            EXPECT_TRUE(std::signbit(Reduce::NaNPropagatingMin<double>::combine(0.0, -0.0)));
        }

        TEST(Small_Reduce1D, TheIdentityOfAMaximumIsMinusInfinity)
        {
            EXPECT_EQ(Reduce::NaNPropagatingMax<double>::identity(),
                      -std::numeric_limits<double>::infinity());
        }

        TEST(Small_Reduce1D, TheIdentityOfAnIntegerMinimumIsTheLargestInteger)
        {
            EXPECT_EQ(Reduce::NaNPropagatingMin<int32_t>::identity(),
                      std::numeric_limits<int32_t>::max());
        }

        TEST(Small_Reduce1D, ArgMaxKeepsTheFirstIndexOfATie)
        {
            using Pair = Reduce::IndexedValue<float>;
            Reduce::RunningArgMax<Pair> best;
            best.accumulate(Pair{2.0f, 0});
            best.accumulate(Pair{7.0f, 1});
            best.accumulate(Pair{7.0f, 2});

            EXPECT_EQ(best.value().index, int64_t{1});
            EXPECT_EQ(best.value().value, 7.0f);
        }

        TEST(Small_Reduce1D, ArgMinTakesTheSmallestValue)
        {
            using Pair = Reduce::IndexedValue<double>;
            Reduce::RunningArgMin<Pair> best;
            best.accumulate(Pair{4.0, 0});
            best.accumulate(Pair{-1.0, 1});
            best.accumulate(Pair{3.0, 2});

            EXPECT_EQ(best.value().index, int64_t{1});
        }

        TEST(Small_Reduce1D, PlainPairSumAddsEachComponentOnItsOwn)
        {
            using Pair = Reduce::SumPair<double>;
            Reduce::PlainPairSum<Pair> sums;
            sums.accumulate(Pair{1.0, 10.0});
            sums.accumulate(Pair{2.0, 20.0});

            EXPECT_EQ(sums.value().first, 3.0);
            EXPECT_EQ(sums.value().second, 30.0);
        }

        TEST(Small_Reduce1D, ANaNIgnoringMaximumSkipsANaN)
        {
            const double nan = std::numeric_limits<double>::quiet_NaN();

            EXPECT_EQ((fold<Reduce::NaNIgnoringMax<double>, double>({1.0, nan, 3.0, nan})), 3.0);
        }

        TEST(Small_Reduce1D, TheIdentityOfANaNIgnoringMaximumIsMinusInfinity)
        {
            EXPECT_EQ(Reduce::NaNIgnoringMax<double>::identity(),
                      -std::numeric_limits<double>::infinity());
        }

        /** @brief Holds the work-items of the group_fold runs. */
        constexpr std::size_t K_FOLD_LANES = 32;

        /** @brief Holds the terms the group_fold runs fold. */
        constexpr std::size_t K_FOLD_TERMS = 1000;

        /** @brief Returns terms of both signs and of magnitudes 1e7 and below 1.3, in which every order of the sum gives other bits. */
        static std::vector<float> ill_conditioned_terms()
        {
            std::vector<float> values(K_FOLD_TERMS);
            for (std::size_t i = 0; i < K_FOLD_TERMS; ++i)
            {
                const float magnitude = (i % 7 == 0) ? 1.0e7f : 0.1f * static_cast<float>(i % 13);
                values[i] = (i % 2 == 0) ? magnitude : -magnitude;
            }
            return values;
        }

        /** @brief Returns the halving-tree sum on the host: lane l feeds terms l, l + lanes, ... to four slots in turn, merged ((s0 + s1) + s2) + s3; then slot l adds slot l + offset, offset halving. */
        static float halving_tree_sum(const std::vector<float>& terms,
                                      std::size_t lanes = K_FOLD_LANES)
        {
            std::vector<float> slots(lanes, 0.0f);
            for (std::size_t lane = 0; lane < lanes; ++lane)
            {
                float turn[4] = {0.0f, 0.0f, 0.0f, 0.0f};
                std::size_t k = 0;
                for (std::size_t i = lane; i < terms.size(); i += lanes)
                {
                    turn[k % 4] += terms[i];
                    ++k;
                }
                slots[lane] = ((turn[0] + turn[1]) + turn[2]) + turn[3];
            }
            for (std::size_t offset = lanes / 2; offset > 0; offset /= 2)
            {
                for (std::size_t lane = 0; lane < offset; ++lane)
                {
                    slots[lane] = slots[lane] + slots[lane + offset];
                }
            }
            return slots[0];
        }

        /** @brief Runs the reductions on the host CPU queue. */
        class Medium_Reduce1DOnDevice : public HostDeviceTest
        {
            protected:
                /** @brief Folds the terms in one work-group of K_FOLD_LANES items with PlainSum and the given ending. */
                template<typename Ending>
                float group_fold_sum(const std::vector<float>& terms)
                {
                    const SharedArray<float> in(queue(), terms);
                    SharedArray<float> out(queue(), 1);
                    const float* source = in.get();
                    float* target = out.get();
                    const std::size_t n = terms.size();

                    queue().submit([&](sycl::handler& h)
                    {
                        sycl::local_accessor<float, 1> tile(sycl::range<1>(K_FOLD_LANES), h);
                        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(K_FOLD_LANES),
                                                         sycl::range<1>(K_FOLD_LANES)),
                                       [=](sycl::nd_item<1> it)
                        {
                            const Reduce::LaneWalk walk{it.get_local_id(0), n, K_FOLD_LANES};
                            Reduce::group_fold<Reduce::PlainSum, float, Ending>(
                                it, K_FOLD_LANES, tile, walk,
                                [=](std::size_t i) { return source[i]; },
                                [=](float folded) { target[0] = folded; });
                        });
                    }).wait();
                    return out.get()[0];
                }

                /** @brief Returns the one-launch compensated sum of terms in K_STAGED_PLAN. */
                float staged_sum(const std::vector<float>& terms)
                {
                    const SharedArray<float> in(queue(), terms);
                    SharedArray<float> out(queue(), 1);
                    SharedArray<float> partials(queue(), K_PARTIALS);

                    Reduce::reduce<Reduce::CompensatedSum>(
                        queue(), K_STAGED_PLAN, in.get(), out.get(), terms.size(), partials.get(),
                        [](float x) { return x; }, [](float value, std::size_t) { return value; },
                        {}).wait();
                    return out.get()[0];
                }

                /** @brief Returns the two-launch fold: group partials by one kernel, then folded on the host in group order. */
                float two_launch_sum(const std::vector<float>& terms)
                {
                    const std::size_t groups = K_STAGED_PLAN.groups;
                    const std::size_t local = K_STAGED_PLAN.local;
                    const SharedArray<float> in(queue(), terms);
                    SharedArray<float> partials(queue(), groups);
                    const float* source = in.get();
                    float* target = partials.get();
                    const std::size_t n = terms.size();

                    queue().submit([&](sycl::handler& h)
                    {
                        sycl::local_accessor<float, 1> tile(sycl::range<1>(local), h);
                        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(groups * local),
                                                         sycl::range<1>(local)),
                                       [=](sycl::nd_item<1> it)
                        {
                            const std::size_t group = it.get_group(0);
                            Reduce::group_fold<Reduce::CompensatedSum, float>(
                                it, local, tile, Reduce::LaneWalk{it.get_global_id(0), n, groups * local},
                                [=](std::size_t i) { return source[i]; },
                                [=](float folded) { target[group] = folded; });
                        });
                    }).wait();

                    Reduce::CompensatedSum<float> sum;
                    for (const float partial : partials.values())
                    {
                        sum.accumulate(partial);
                    }
                    return sum.value();
                }

                /** @brief Returns the index the one-launch RunningArgMax fold picks over values. */
                std::int64_t staged_argmax(const std::vector<float>& values)
                {
                    using Pair = Reduce::IndexedValue<float>;
                    const SharedArray<float> in(queue(), values);
                    SharedArray<std::int64_t> out(queue(), 1);
                    SharedArray<Pair> partials(queue(), K_PARTIALS);
                    const float* source = in.get();

                    Reduce::reduce_indexed<Reduce::RunningArgMax>(
                        queue(), K_STAGED_PLAN, values.size(),
                        [=](std::size_t i) { return Pair{source[i], static_cast<std::int64_t>(i)}; },
                        out.get(), partials.get(),
                        [](Pair best, std::size_t) { return best.index; }, {}).wait();
                    return out.get()[0];
                }

                /** @brief Holds the staged geometry of these runs: 16 groups of 32. */
                static constexpr Reduce::Plan K_STAGED_PLAN{16, 32};
        };

        /** @brief Returns K_COUNT ones with the given (index, value) pairs planted. */
        static std::vector<float> ones_with(std::initializer_list<std::pair<std::size_t, float>> planted)
        {
            std::vector<float> values(K_COUNT, 1.0f);
            for (const auto& entry : planted)
            {
                values[entry.first] = entry.second;
            }
            return values;
        }

        TEST_F(Medium_Reduce1DOnDevice, AOneLaunchSumEqualsTheTwoLaunchFoldBitForBit)
        {
            std::vector<float> terms = ill_conditioned_terms();
            terms.resize(K_COUNT, 0.3f);

            EXPECT_EQ(staged_sum(terms), two_launch_sum(terms));
        }

        TEST_F(Medium_Reduce1DOnDevice, AOneLaunchSumRepeatsItsBitsAtOneShape)
        {
            std::vector<float> terms = ill_conditioned_terms();
            terms.resize(K_COUNT, 0.3f);

            EXPECT_EQ(staged_sum(terms), staged_sum(terms));
        }

        TEST_F(Medium_Reduce1DOnDevice, AStagedArgMaxTakesANaNAtIndexZero)
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();

            EXPECT_EQ(staged_argmax(ones_with({{0, nan}, {30000, 9.0f}})), std::int64_t{0});
        }

        TEST_F(Medium_Reduce1DOnDevice, AStagedArgMaxSkipsANaNInTheMiddle)
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();

            EXPECT_EQ(staged_argmax(ones_with({{777, nan}, {30000, 9.0f}})), std::int64_t{30000});
        }

        TEST_F(Medium_Reduce1DOnDevice, AStagedArgMaxKeepsTheFirstOfATieAcrossGroups)
        {
            EXPECT_EQ(staged_argmax(ones_with({{40001, 9.0f}, {30000, 9.0f}})), std::int64_t{30000});
        }

        TEST_F(Medium_Reduce1DOnDevice, AStagedArgMaxOfEqualValuesIsIndexZero)
        {
            EXPECT_EQ(staged_argmax(ones_with({})), std::int64_t{0});
        }

        TEST_F(Medium_Reduce1DOnDevice, AHalvingTreeEndingFoldsInTheTreeOrder)
        {
            const std::vector<float> terms = ill_conditioned_terms();

            EXPECT_EQ(group_fold_sum<Reduce::HalvingTreeEnding>(terms), halving_tree_sum(terms));
        }

        TEST_F(Medium_Reduce1DOnDevice, AHalvingTreeToAllEndingHandsTheTreeSumToEveryItem)
        {
            const std::vector<float> terms = ill_conditioned_terms();
            const SharedArray<float> in(queue(), terms);
            SharedArray<float> out(queue(), K_FOLD_LANES);
            const float* source = in.get();
            float* target = out.get();
            const std::size_t n = terms.size();

            queue().submit([&](sycl::handler& h)
            {
                sycl::local_accessor<float, 1> tile(sycl::range<1>(K_FOLD_LANES), h);
                h.parallel_for(sycl::nd_range<1>(sycl::range<1>(K_FOLD_LANES),
                                                 sycl::range<1>(K_FOLD_LANES)),
                               [=](sycl::nd_item<1> it)
                {
                    const std::size_t lid = it.get_local_id(0);
                    Reduce::group_fold<Reduce::PlainSum, float, Reduce::HalvingTreeToAllEnding>(
                        it, K_FOLD_LANES, tile, Reduce::LaneWalk{lid, n, K_FOLD_LANES},
                        [=](std::size_t i) { return source[i]; },
                        [=](float folded) { target[lid] = folded; });
                });
            }).wait();

            EXPECT_EQ(out.values(), std::vector<float>(K_FOLD_LANES, halving_tree_sum(terms)));
        }

        TEST_F(Medium_Reduce1DOnDevice, ASubGroupTailEndingFoldsInTheTreeOrder)
        {
            const std::vector<float> terms = ill_conditioned_terms();

            EXPECT_EQ(group_fold_sum<Reduce::SubGroupTailEnding>(terms), halving_tree_sum(terms));
        }

        TEST_F(Medium_Reduce1DOnDevice, TheStagedAndTheSequentialSumGiveTheExactSum)
        {
            const SharedArray<float> in(queue(), cycle_of_seven());
            SharedArray<float> staged(queue(), 1);
            SharedArray<float> sequential(queue(), 1);
            SharedArray<float> partials(queue(), K_PARTIALS);
            const auto identity = [](float x) { return x; };
            const auto keep = [](float value, std::size_t) { return value; };

            Reduce::reduce<Reduce::CompensatedSum>(queue(), Reduce::Plan{16, 32}, in.get(),
                                                   staged.get(), K_COUNT, partials.get(),
                                                   identity, keep, {}).wait();
            Reduce::reduce<Reduce::CompensatedSum>(queue(), Reduce::Plan{}, in.get(),
                                                   sequential.get(), K_COUNT, partials.get(),
                                                   identity, keep, {}).wait();

            // Each term and partial sum is an integer below 2^24, so both folds are exact.
            EXPECT_EQ(staged.get()[0], K_EXACT_SUM);
            EXPECT_EQ(sequential.get()[0], K_EXACT_SUM);
        }

        TEST_F(Medium_Reduce1DOnDevice, FinalizeReceivesTheElementCount)
        {
            const SharedArray<double> in(queue(), std::vector<double>{2.0, 4.0, 6.0, 8.0});
            SharedArray<double> mean(queue(), 1);
            SharedArray<double> partials(queue(), K_PARTIALS);

            Reduce::reduce<Reduce::CompensatedSum>(
                queue(), in.get(), mean.get(), 4, partials.get(), K_PARTIALS,
                [](double x) { return x; },
                [](double value, std::size_t n) { return value / static_cast<double>(n); },
                {}).wait();

            EXPECT_EQ(mean.get()[0], 5.0);
        }

        /**
         * @brief Folds the terms of one work-group with SubGroupTailEnding at a fixed width.
         * @tparam Lanes The sub-group width; the SPIR-V pass alone asks for it.
         */
        template<int Lanes>
        struct FixedWidthTailFold
        {
            /** @brief Items of the work-group, two of the widest sub-groups. */
            static constexpr std::size_t K_ITEMS = 128;

            const float* source;                 /**< The terms. */
            float* target;                       /**< Takes the sum. */
            std::size_t count;                   /**< How many terms there are. */
            sycl::local_accessor<float, 1> tile; /**< A slot for each item. */

            /** @brief Folds the lane of one item. */
#if defined(__SYCL_DEVICE_ONLY__) && defined(__SPIR__)
            [[sycl::reqd_sub_group_size(Lanes)]]
#endif
            void operator()(sycl::nd_item<1> item) const
            {
                const float* const terms = source;
                float* const sum = target;
                Reduce::group_fold<Reduce::PlainSum, float, Reduce::SubGroupTailEnding>(
                    item, K_ITEMS, tile, Reduce::LaneWalk{item.get_local_id(0), count, K_ITEMS},
                    [=](std::size_t i) { return terms[i]; },
                    [=](float folded) { sum[0] = folded; });
            }
        };

        /** @brief Runs the sub-group fold at the width a type names, where the CPU has it. */
        template<typename Width>
        class Medium_SubGroupTailWidths : public HostDeviceTest
        {
            protected:
                /** @brief Skips a width the CPU device does not list. */
                void SetUp() override
                {
                    HostDeviceTest::SetUp();
                    if (IsSkipped())
                        return;
                    const std::vector<std::size_t> widths =
                        queue().get_device().get_info<sycl::info::device::sub_group_sizes>();
                    if (std::find(widths.begin(), widths.end(),
                                  static_cast<std::size_t>(Width::value)) == widths.end())
                        GTEST_SKIP() << "the CPU device has no sub-group of " << Width::value;
                }

                /** @brief Returns the fold of the terms at this width. */
                static float fold_sum(const std::vector<float>& terms)
                {
                    using Fold = FixedWidthTailFold<Width::value>;
                    const SharedArray<float> in(queue(), terms);
                    SharedArray<float> out(queue(), 1);
                    queue().submit([&](sycl::handler& h)
                    {
                        const Fold fold{in.get(), out.get(), terms.size(),
                                        sycl::local_accessor<float, 1>(
                                            sycl::range<1>(Fold::K_ITEMS), h)};
                        h.parallel_for(sycl::nd_range<1>(sycl::range<1>(Fold::K_ITEMS),
                                                         sycl::range<1>(Fold::K_ITEMS)),
                                       fold);
                    }).wait();
                    return out.get()[0];
                }
        };

        using SubGroupWidths =
            ::testing::Types<std::integral_constant<int, 8>, std::integral_constant<int, 16>,
                             std::integral_constant<int, 32>, std::integral_constant<int, 64>>;
        SB_TYPED_TEST_SUITE(Medium_SubGroupTailWidths, SubGroupWidths);

        TYPED_TEST(Medium_SubGroupTailWidths, FoldsInTheTreeOrder)
        {
            const std::vector<float> terms = ill_conditioned_terms();

            EXPECT_EQ(this->fold_sum(terms),
                      halving_tree_sum(terms, FixedWidthTailFold<TypeParam::value>::K_ITEMS));
        }
    } // namespace Test
} // namespace SushiBLAS
