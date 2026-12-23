/**************************************************************************/
/* test_prepared_divisor.cpp                                              */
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
 * @file test_prepared_divisor.cpp
 * @brief Tests that PreparedDivisor gives the bits of the division it replaces.
 * @author Mustafa Garip
 */

#include <cmath>
#include <complex>
#include <cstdint>
#include <cstring>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/arithmetic/prepared_divisor.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds the random pairs a comparison divides.
            constexpr int K_PAIRS = 200000;

            /** @brief Returns whether two values hold the same bits. */
            template<typename R>
            [[nodiscard]] bool same_bits(R a, R b) noexcept
            {
                return std::memcmp(&a, &b, sizeof(R)) == 0;
            }

            /**
             * @brief Counts the random pairs whose prepared quotient has other bits than `/`.
             * @param exponents The magnitudes lie between 2^-exponents and 2^exponents.
             */
            template<typename R>
            [[nodiscard]] int differing_quotients(int exponents)
            {
                std::mt19937_64 engine(17);
                std::uniform_real_distribution<R> mantissa(R(1), R(2));
                std::uniform_int_distribution<int> exponent(-exponents, exponents);
                int differing = 0;
                for (int i = 0; i < K_PAIRS; ++i)
                {
                    const R a = std::ldexp(mantissa(engine), exponent(engine));
                    const R b = -std::ldexp(mantissa(engine), exponent(engine));
                    const Kernels::PreparedDivisor<R> divisor(b);
                    differing += same_bits(divisor.quotient(a), a / b) ? 0 : 1;
                }
                return differing;
            }

            /** @brief Counts the pairs of @p values whose prepared quotient has other bits. */
            template<typename R>
            [[nodiscard]] int differing_quotients_of(const std::vector<R>& values)
            {
                int differing = 0;
                for (const R a : values)
                    for (const R b : values)
                    {
                        const R quotient = Kernels::PreparedDivisor<R>(b).quotient(a);
                        const R divided = a / b;
                        const bool both_nan = quotient != quotient && divided != divided;
                        differing += both_nan || same_bits(quotient, divided) ? 0 : 1;
                    }
                return differing;
            }

            /** @brief Returns zeros, subnormals, the limits, infinities and the range's ends. */
            template<typename R>
            [[nodiscard]] std::vector<R> edge_values(int range)
            {
                using Limits = std::numeric_limits<R>;
                return {R(0), R(-0.0), R(1), R(-1), R(3), R(1) / R(3), Limits::min(),
                        Limits::denorm_min(), Limits::max(), Limits::lowest(),
                        Limits::infinity(), -Limits::infinity(), Limits::quiet_NaN(),
                        std::ldexp(R(1), range), std::ldexp(R(1), -range),
                        std::ldexp(R(1.75), range), std::ldexp(R(1.75), -range)};
            }
        } // namespace

        /// @brief Tests that a float quotient inside the range has the bits of the division.
        TEST(Small_PreparedDivisor, AFloatQuotientHasTheBitsOfTheDivision)
        {
            EXPECT_EQ(differing_quotients<float>(59), 0);
        }

        /// @brief Tests that a double quotient inside the range has the bits of the division.
        TEST(Small_PreparedDivisor, ADoubleQuotientHasTheBitsOfTheDivision)
        {
            EXPECT_EQ(differing_quotients<double>(399), 0);
        }

        /// @brief Tests that zeros, limits and range ends divide in float as `/` does.
        TEST(Small_PreparedDivisor, FloatEdgeValuesDivideAsTheOperatorDoes)
        {
            EXPECT_EQ(differing_quotients_of(edge_values<float>(60)), 0);
        }

        /// @brief Tests that zeros, limits and range ends divide in double as `/` does.
        TEST(Small_PreparedDivisor, DoubleEdgeValuesDivideAsTheOperatorDoes)
        {
            EXPECT_EQ(differing_quotients_of(edge_values<double>(400)), 0);
        }

        /// @brief Tests that a zero right-hand side is covered, so its chunk is solved once.
        TEST(Small_PreparedDivisor, CoversAPositiveZeroAndNoNegativeOne)
        {
            const Kernels::PreparedDivisor<float> divisor(3.0F);

            EXPECT_TRUE(divisor.covers(0.0F));
            EXPECT_FALSE(divisor.covers(-0.0F));
        }

        /// @brief Tests that a covered value's refined quotient has the bits of the division.
        TEST(Small_PreparedDivisor, ACoveredValuesRefinedQuotientHasTheBitsOfTheDivision)
        {
            int covered = 0;
            for (const double a : edge_values<double>(400))
                for (const double b : edge_values<double>(400))
                {
                    const Kernels::PreparedDivisor<double> divisor(b);
                    if (!divisor.covers(a))
                        continue;
                    ++covered;
                    EXPECT_TRUE(same_bits(divisor.refined(a), a / b)) << a << " over " << b;
                }
            EXPECT_GT(covered, 0);
        }

        /// @brief Tests that a complex quotient is the one divide gives.
        TEST(Small_PreparedDivisor, AComplexQuotientIsTheOneDivideGives)
        {
            using Complex = std::complex<double>;
            const Complex value(3.0, -5.0);
            const Complex divisor(0.7, 1.9);

            EXPECT_EQ(Kernels::PreparedDivisor<Complex>(divisor).quotient(value),
                      Kernels::divide(value, divisor));
        }
    } // namespace Test
} // namespace SushiBLAS
