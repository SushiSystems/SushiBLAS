/**************************************************************************/
/* test_lu.cpp                                                            */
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
 * @file test_lu.cpp
 * @brief Tests that the SYCL batched LU and its solve equal the reference bit for bit.
 * @author Mustafa Garip
 */

#include <limits>
#include <string>
#include <vector>
#include <algorithm>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/linalg_kernels/sycl/lu.hpp>
#include <SushiBLAS/linalg_kernels/reference/lu.hpp>

#include "support/seeded_values.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a batch whose matrix 2 repeats its first row, so a pivot vanishes once n > 1. */
            std::vector<double> batch_with_a_repeated_row(std::size_t batch, std::size_t n,
                                                          unsigned seed)
            {
                std::vector<double> a = seeded_values<double>(batch * n * n, seed);
                if (n > 1)
                    std::copy(a.begin() + 2 * n * n, a.begin() + 2 * n * n + n,
                              a.begin() + 2 * n * n + n);
                return a;
            }

            /** @brief Returns a batch of matrices whose diagonal outweighs each row. */
            template<typename T>
            std::vector<T> dominant_batch(std::size_t batch, std::size_t n, unsigned seed)
            {
                std::vector<T> a = seeded_values<T>(batch * n * n, seed);
                for (std::size_t b = 0; b < batch; ++b)
                    for (std::size_t i = 0; i < n; ++i)
                        a[b * n * n + i * n + i] += static_cast<T>(n);
                return a;
            }

            /** @brief Expects the solve of order @p n on @p queue to give the reference's bits. */
            template<typename T>
            void expect_solve_equals_reference(sycl::queue& queue, std::size_t n)
            {
                constexpr std::size_t K_RHS = 3;
                constexpr std::size_t K_BATCH = 2;
                std::vector<T> a = dominant_batch<T>(K_BATCH, n, 32);
                std::vector<std::uint32_t> pivots(K_BATCH * n);
                std::vector<std::uint32_t> singular(K_BATCH);
                Kernels::Reference::lu_factor(a.data(), pivots.data(), singular.data(), n, K_BATCH);
                const std::vector<T> rhs = seeded_values<T>(K_BATCH * n * K_RHS, 33);
                std::vector<T> expected = rhs;
                Kernels::Reference::lu_solve(a.data(), pivots.data(), expected.data(), n, K_RHS,
                                             K_BATCH);

                const SharedArray<T> factors(queue, a);
                const SharedArray<std::uint32_t> device_pivots(queue, pivots);
                SharedArray<T> x(queue, rhs);
                Kernels::SYCL::lu_solve(queue, factors.get(), device_pivots.get(), x.get(), n,
                                        K_RHS, K_BATCH, {})
                    .wait();

                EXPECT_EQ(x.values(), expected);
            }

            /** @brief One order the factor is run at. */
            struct FactorRow
            {
                    const char* name; /**< The row's suffix. */
                    std::size_t n;    /**< The order of each matrix. */
            };

            /** @brief Returns the orders: one, small and larger than a block. */
            std::vector<FactorRow> factor_rows()
            {
                return {{"OrderOne", 1}, {"OrderSeven", 7}, {"OrderSeventy", 70}};
            }

            /// @brief Names a row, which gtest takes as the test's suffix.
            std::string factor_row_name(const ::testing::TestParamInfo<FactorRow>& info)
            {
                return info.param.name;
            }
        } // namespace

        /** @brief Runs the kernels on the host CPU queue. */
        class Medium_SYCLLU : public HostDeviceTest
        {

        };

        /** @brief Runs the factor on the host CPU queue, one order at a time. */
        class Medium_SYCLLUFactor : public HostDeviceTest, public ::testing::WithParamInterface<FactorRow>
        {

        };

        TEST_P(Medium_SYCLLUFactor, FactorEqualsTheReferenceWithASingularMatrixInTheBatch)
        {
            const std::size_t n = GetParam().n;
            constexpr std::size_t K_BATCH = 4;
            std::vector<double> a = batch_with_a_repeated_row(K_BATCH, n, 31);
            std::vector<double> expected = a;
            std::vector<std::uint32_t> expected_pivots(K_BATCH * n);
            std::vector<std::uint32_t> expected_singular(K_BATCH);
            Kernels::Reference::lu_factor(expected.data(), expected_pivots.data(),
                                          expected_singular.data(), n, K_BATCH);

            SharedArray<double> device_a(queue(), a);
            SharedArray<std::uint32_t> pivots(queue(), K_BATCH * n);
            SharedArray<std::uint32_t> singular(queue(), K_BATCH);
            Kernels::SYCL::lu_factor(queue(), device_a.get(), pivots.get(), singular.get(), n,
                                     K_BATCH, {})
                .wait();

            EXPECT_EQ(singular.values(), expected_singular);
            EXPECT_EQ(pivots.values(), expected_pivots);
            EXPECT_EQ(device_a.values(), expected);
        }

        TEST_P(Medium_SYCLLUFactor, TheRankOneFactorEqualsTheReferenceWithASingularMatrixInTheBatch)
        {
            const std::size_t n = GetParam().n;
            constexpr std::size_t K_BATCH = 4;
            std::vector<double> a = batch_with_a_repeated_row(K_BATCH, n, 37);
            std::vector<double> expected = a;
            std::vector<std::uint32_t> expected_pivots(K_BATCH * n);
            std::vector<std::uint32_t> expected_singular(K_BATCH);
            Kernels::Reference::lu_factor(expected.data(), expected_pivots.data(),
                                          expected_singular.data(), n, K_BATCH);

            SharedArray<double> device_a(queue(), a);
            SharedArray<std::uint32_t> pivots(queue(), K_BATCH * n);
            SharedArray<std::uint32_t> singular(queue(), K_BATCH);
            Kernels::SYCL::lu_factor_rank_one(queue(), device_a.get(), pivots.get(),
                                              singular.get(), n, K_BATCH, {})
                .wait();

            EXPECT_EQ(singular.values(), expected_singular);
            EXPECT_EQ(pivots.values(), expected_pivots);
            EXPECT_EQ(device_a.values(), expected);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLLUFactor, ::testing::ValuesIn(factor_rows()),
                                 factor_row_name);

        /**
         * @brief Tests that a NaN leaves max|a| to the other elements on both lanes: the first
         *        step pivots on row 1, and the NaN stops the factor only at the last step.
         */
        TEST_F(Medium_SYCLLU, FactorLeavesANaNOutOfTheSingularBoundAsTheReferenceDoes)
        {
            constexpr std::size_t K_N = 3;
            const double nan = std::numeric_limits<double>::quiet_NaN();
            std::vector<double> a = {1.0, 0.0, nan, 4.0, 1.0, 0.0, 0.0, 0.0, 5.0};
            std::vector<std::uint32_t> expected_pivots(K_N);
            std::vector<std::uint32_t> expected_singular(1);
            Kernels::Reference::lu_factor(a.data(), expected_pivots.data(),
                                          expected_singular.data(), K_N, 1);

            SharedArray<double> device_a(queue(), std::vector<double>{1.0, 0.0, nan, 4.0, 1.0,
                                                                      0.0, 0.0, 0.0, 5.0});
            SharedArray<std::uint32_t> pivots(queue(), K_N);
            SharedArray<std::uint32_t> singular(queue(), 1);
            Kernels::SYCL::lu_factor(queue(), device_a.get(), pivots.get(), singular.get(), K_N, 1,
                                     {})
                .wait();

            EXPECT_EQ(expected_pivots, (std::vector<std::uint32_t>{1, 1, 2}));
            EXPECT_EQ(pivots.values(), expected_pivots);
            EXPECT_EQ(singular.values(), expected_singular);
        }

        TEST_F(Medium_SYCLLU, SolveEqualsTheReference)
        {
            expect_solve_equals_reference<double>(queue(), 9);
        }

        TEST_F(Medium_SYCLLU, SingleSolveOfOrderSeventyEqualsTheReference)
        {
            expect_solve_equals_reference<float>(queue(), 70);
        }
    } // namespace Test
} // namespace SushiBLAS
