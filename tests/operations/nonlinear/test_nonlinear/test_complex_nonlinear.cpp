/**************************************************************************/
/* test_complex_nonlinear.cpp                                             */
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
 * @file test_complex_nonlinear.cpp
 * @brief Tests complex sigmoid, tanh, sqrt and log against hand values, and elu's refusal.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <limits>
#include <complex>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/nonlinear/nonlinear.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>
#include <SushiBLAS/tensor_expectations/tolerance_bounds.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>
#include <SushiBLAS/typed_suite_naming/default_type_names.hpp>
using namespace SushiBLAS::Test;

namespace
{
    /// @brief Absolute per-component tolerance: 16 FLOAT32 roundings of a value of order one.
    constexpr double K_COMPLEX32_TOLERANCE = absolute_tolerance<float>(16);

    /// @brief Absolute per-component tolerance: 1024 FLOAT64 roundings of a value of order one.
    constexpr double K_COMPLEX64_TOLERANCE = absolute_tolerance<double>(1024);

    /// @brief ELU slope applied to inputs whose real part is not positive.
    constexpr double K_ELU_ALPHA = 1.0;

    /**
     * @brief Returns the five probe inputs (0,0), (1,0), (0,1), (1,1) and (-2,0.5).
     */
    template<typename T>
    std::vector<std::complex<T>> probe_inputs()
    {
        return {std::complex<T>(0, 0), std::complex<T>(1, 0), std::complex<T>(0, 1),
                std::complex<T>(1, 1), std::complex<T>(-2, 0.5)};
    }

    /**
     * @brief Returns the per-component tolerance for the complex element type T.
     */
    template<typename T>
    constexpr double tolerance_for()
    {
        return sizeof(T) == sizeof(float) ? K_COMPLEX32_TOLERANCE : K_COMPLEX64_TOLERANCE;
    }

    /**
     * @brief Applies @p reference to every probe input on the host.
     */
    template<typename T, typename Reference>
    std::vector<std::complex<T>> host_expected(Reference reference)
    {
        std::vector<std::complex<T>> expected;
        for (const std::complex<T>& x : probe_inputs<T>())
            expected.push_back(reference(x));
        return expected;
    }
} // namespace

/**
 * @brief Typed fixture; T is the real component type of the complex element.
 */
template<typename T>
class Medium_ComplexNonlinearTest : public SushiBLASTest
{

};

using ComplexComponentTypes = ::testing::Types<float, double>;
SB_TYPED_TEST_SUITE(Medium_ComplexNonlinearTest, ComplexComponentTypes);

TYPED_TEST(Medium_ComplexNonlinearTest, SigmoidMatchesHostReference)
{
    using C = std::complex<TypeParam>;
    auto t = this->template create_initialized_tensor<C>({5}, probe_inputs<TypeParam>());

    SushiBLAS::NonLinearOps(this->recorder()).sigmoid(t);
    this->recording->run().value();

    auto expected = this->template create_initialized_tensor<C>(
        {5}, host_expected<TypeParam>([](const C& x) { return C(1) / (C(1) + std::exp(-x)); }));
    SB_ASSERT_TENSOR_NEAR(t, expected, tolerance_for<TypeParam>(), C);
}

TYPED_TEST(Medium_ComplexNonlinearTest, TanhMatchesHostReference)
{
    using C = std::complex<TypeParam>;
    auto t = this->template create_initialized_tensor<C>({5}, probe_inputs<TypeParam>());

    SushiBLAS::NonLinearOps(this->recorder()).tanh(t);
    this->recording->run().value();

    auto expected = this->template create_initialized_tensor<C>(
        {5}, host_expected<TypeParam>([](const C& x) { return std::tanh(x); }));
    SB_ASSERT_TENSOR_NEAR(t, expected, tolerance_for<TypeParam>(), C);
}

TYPED_TEST(Medium_ComplexNonlinearTest, EluRefusesComplex)
{
    using C = std::complex<TypeParam>;
    auto t = this->template create_initialized_tensor<C>({5}, probe_inputs<TypeParam>());

    EXPECT_THROW(SushiBLAS::NonLinearOps(this->recorder())
        .elu(t, K_ELU_ALPHA), std::invalid_argument);
}

/// @brief Runs the complex sqrt and log edge cases.
class Medium_ComplexSqrtLogTest : public SushiBLASTest
{

};

/**
 * @brief Tests that sqrt of (x, +inf) is (+inf, +inf) for a positive and a negative x.
 */
TEST_F(Medium_ComplexSqrtLogTest, SqrtOfInfiniteImaginaryPartIsInfinite)
{
    using C = std::complex<double>;
    const double inf = std::numeric_limits<double>::infinity();
    auto t = create_initialized_tensor<C>({2}, {C(4.0, inf), C(-4.0, inf)});

    SushiBLAS::ElementwiseOps(recorder()).sqrt(t);
    recording->run().value();

    const std::vector<C> got = read_tensor<C>(t);
    ASSERT_EQ(got.size(), std::size_t{2});
    EXPECT_TRUE(std::isinf(got[0].real()) && got[0].real() > 0.0);
    EXPECT_TRUE(std::isinf(got[0].imag()) && got[0].imag() > 0.0);
    EXPECT_TRUE(std::isinf(got[1].real()) && got[1].real() > 0.0);
    EXPECT_TRUE(std::isinf(got[1].imag()) && got[1].imag() > 0.0);
}

/**
 * @brief Tests that log of (1, 1e-4) keeps the real part 0.5 * log1p(1e-8) to full precision.
 */
TEST_F(Medium_ComplexSqrtLogTest, LogNearTheUnitCircleKeepsItsRealPart)
{
    using C = std::complex<double>;
    auto t = create_initialized_tensor<C>({1}, {C(1.0, 1e-4)});

    SushiBLAS::ElementwiseOps(recorder()).log(t);
    recording->run().value();

    const C got = read_tensor<C>(t)[0];
    EXPECT_NEAR(5.0e-9 - 2.5e-17, got.real(), absolute_tolerance<double>(16, 5.0e-9));
    EXPECT_NEAR(1e-4 - 1e-12 / 3.0, got.imag(), absolute_tolerance<double>(8, 1.0e-4));
}
