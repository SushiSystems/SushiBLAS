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

#include <cmath>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <initializer_list>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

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

        TEST(Small_Reduce1D, APlanStaysWithinTheScratchAndTheGroupCap)
        {
            const Device::Profile cpu = cpu_with(64, 64);
            const std::size_t n = std::size_t{1} << 22;

            EXPECT_LE(Reduce::plan(cpu, n, 1000).groups, Reduce::K_MAX_GROUPS);
            EXPECT_EQ(Reduce::plan(cpu, n, 10).groups, std::size_t{10});
            EXPECT_TRUE(Reduce::plan(cpu, n, 1).sequential());
            EXPECT_EQ(Reduce::plan(cpu, n, 10).local, Reduce::group_width(cpu));
        }

        TEST(Small_Reduce1D, CompensatedSumKeepsTheSmallTermsOfALargeSum)
        {
            EXPECT_EQ(compensated_sum_around(1.0e8f, 1.0f, 1000), 1000.0f);
        }

        TEST(Small_Reduce1D, CompensatedSumOfAnInfinityIsThatInfinity)
        {
            Reduce::CompensatedSum<double> sum;
            sum.accumulate(1.0);
            sum.accumulate(std::numeric_limits<double>::infinity());

            EXPECT_EQ(sum.value(), std::numeric_limits<double>::infinity());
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

        /** @brief Returns the halving-tree sum of the terms on the host: lane l adds terms l, l + lanes, ...; then slot l adds slot l + offset, offset halving. */
        static float halving_tree_sum(const std::vector<float>& terms)
        {
            std::vector<float> slots(K_FOLD_LANES, 0.0f);
            for (std::size_t lane = 0; lane < K_FOLD_LANES; ++lane)
            {
                for (std::size_t i = lane; i < terms.size(); i += K_FOLD_LANES)
                {
                    slots[lane] += terms[i];
                }
            }
            for (std::size_t offset = K_FOLD_LANES / 2; offset > 0; offset /= 2)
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
        };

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
    } // namespace Test
} // namespace SushiBLAS
