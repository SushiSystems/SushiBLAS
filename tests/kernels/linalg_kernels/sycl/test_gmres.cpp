/**************************************************************************/
/* test_gmres.cpp                                                         */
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
 * @file test_gmres.cpp
 * @brief Tests that the SYCL GMRES, on one group or three, matches the host reference.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cmath>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/tensor_expectations/tolerance_bounds.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/linalg_kernels/sycl/gmres.hpp>
#include <SushiBLAS/linalg_kernels/gmres_workspace.hpp>
#include <SushiBLAS/linalg_kernels/reference/gmres.hpp>

#include "support/seeded_values.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The order of every test system.
            constexpr std::size_t K_N = 300;

            /// @brief Absolute tolerance: 8192 double roundings of a value of order one.
            constexpr double K_SOLVE_TOLERANCE = absolute_tolerance<double>(8192);

            /** @brief Returns a non-symmetric matrix whose diagonal outweighs each row. */
            std::vector<double> dominant_matrix(unsigned seed)
            {
                std::vector<double> a = seeded_values<double>(K_N * K_N, seed);
                for (std::size_t i = 0; i < K_N; ++i)
                    a[i * K_N + i] += static_cast<double>(K_N);
                return a;
            }

            /** @brief Returns the guess that holds zero in every element. */
            std::vector<double> zero_guess()
            {
                return std::vector<double>(K_N, 0.0);
            }

            /** @brief Returns a guess that holds a quiet NaN in every element. */
            std::vector<double> poisoned_guess()
            {
                return std::vector<double>(K_N, std::numeric_limits<double>::quiet_NaN());
            }

            /** @brief Holds what one device solve wrote. */
            struct DeviceSolve
            {
                    std::vector<double> x;        /**< The solution. */
                    std::uint32_t iterations = 0; /**< Inner iterations taken. */
                    double residual = 0.0;        /**< The reported relative residual. */
                    std::uint32_t counter = 0;    /**< The grid counter after the solve. */
            };

            /** @brief Holds the work-groups the grid tests split a solve over. */
            constexpr std::uint32_t K_GRID_GROUPS = 3;

            /**
             * @brief Runs the SYCL solve on @p q from the guess @p x_start on @p groups groups,
             *        or returns no solve when the device does not hold that many at once.
             */
            std::optional<DeviceSolve> run_device_on(sycl::queue& q, const std::vector<double>& a,
                                                     const std::vector<double>& b,
                                                     const std::vector<double>& x_start,
                                                     const Kernels::GmresSettings& settings,
                                                     std::uint32_t groups)
            {
                const SharedArray<double> matrix(q, a);
                const SharedArray<double> rhs(q, b);
                SharedArray<double> x(q, x_start);
                SharedArray<std::uint32_t> iterations(q, 1);
                SharedArray<double> residual(q, 1);
                SharedArray<std::uint32_t> counter(q, std::vector<std::uint32_t>(1, 0U));
                const Kernels::GmresLayout layout(K_N, settings.restart, settings.block_size,
                                                  groups);
                SharedArray<unsigned char> workspace(q, layout.bytes(sizeof(double)));
                if (Kernels::SYCL::gmres_groups<double>(q, layout, counter.get()) != groups)
                    return std::nullopt;

                const Kernels::SYCL::GmresOperands<double> operands{
                    matrix.get(), rhs.get(), x.get(), iterations.get(), residual.get()};
                Kernels::SYCL::gmres_on_groups(q, operands, layout, settings, workspace.get(),
                                               counter.get(), groups, {})
                    .wait();

                DeviceSolve out;
                out.x = x.values();
                out.iterations = iterations.values()[0];
                out.residual = residual.values()[0];
                out.counter = counter.values()[0];
                return out;
            }

            /** @brief Runs the SYCL solve on @p q from the guess @p x_start on one group. */
            DeviceSolve run_device(sycl::queue& q, const std::vector<double>& a,
                                   const std::vector<double>& b, const std::vector<double>& x_start,
                                   const Kernels::GmresSettings& settings)
            {
                return *run_device_on(q, a, b, x_start, settings, 1);
            }

            /** @brief Returns the largest absolute difference of two vectors of one length. */
            double largest_difference(const std::vector<double>& a, const std::vector<double>& b)
            {
                double largest = 0.0;
                for (std::size_t i = 0; i < a.size(); ++i)
                    largest = std::max(largest, std::abs(a[i] - b[i]));
                return largest;
            }

            /** @brief Returns how far apart two iteration counts are. */
            std::uint32_t iteration_distance(std::uint32_t a, std::uint32_t b)
            {
                return a > b ? a - b : b - a;
            }

            /**
             * @brief Expects the solve of seed @p seed on @p groups groups of @p q from @p guess
             *        to match the reference within the tolerance; skips when they do not fit.
             */
            void expect_matches_reference(sycl::queue& q, unsigned seed,
                                          const std::vector<double>& guess, std::uint32_t groups)
            {
                const std::vector<double> a = dominant_matrix(seed);
                const std::vector<double> b = seeded_values<double>(K_N, seed + 1);
                Kernels::GmresSettings settings;
                settings.restart = 4;
                settings.block_size = 3;
                settings.relative_tolerance = K_SOLVE_TOLERANCE;
                std::vector<double> expected = guess;
                std::uint32_t expected_iterations = 0;
                double expected_residual = 0.0;
                Kernels::Reference::gmres(a.data(), b.data(), expected.data(),
                                          &expected_iterations, &expected_residual, K_N, settings);

                const std::optional<DeviceSolve> got =
                    run_device_on(q, a, b, guess, settings, groups);
                if (!got)
                    GTEST_SKIP() << "the device does not hold " << groups << " groups at once";

                EXPECT_LE(got->residual, settings.relative_tolerance);
                EXPECT_LE(iteration_distance(got->iterations, expected_iterations), 1u);
                EXPECT_LE(largest_difference(got->x, expected), K_SOLVE_TOLERANCE);
            }
        } // namespace

        /** @brief Runs the kernel on the host CPU queue. */
        class Medium_SYCLGmres : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLGmres, MatchesTheReferenceWithinTheToleranceFromTheSameNonZeroGuess)
        {
            expect_matches_reference(queue(), 41, seeded_values<double>(K_N, 45), 1);
        }

        TEST_F(Medium_SYCLGmres, ThreeGroupsMatchTheReferenceWithinTheTolerance)
        {
            expect_matches_reference(queue(), 47, zero_guess(), K_GRID_GROUPS);
        }

        TEST_F(Medium_SYCLGmres, ThreeGroupsLeaveTheGridCounterZero)
        {
            const std::vector<double> a = dominant_matrix(49);
            const std::vector<double> b = seeded_values<double>(K_N, 50);
            const Kernels::GmresSettings settings;

            const std::optional<DeviceSolve> got =
                run_device_on(queue(), a, b, zero_guess(), settings, K_GRID_GROUPS);
            if (!got)
                GTEST_SKIP() << "the device does not hold " << K_GRID_GROUPS << " groups at once";

            EXPECT_EQ(got->counter, 0U);
        }

        TEST_F(Medium_SYCLGmres, TwoRunsAgreeBitForBit)
        {
            const std::vector<double> a = dominant_matrix(43);
            const std::vector<double> b = seeded_values<double>(K_N, 44);
            const Kernels::GmresSettings settings;

            const DeviceSolve first = run_device(queue(), a, b, zero_guess(), settings);
            const DeviceSolve second = run_device(queue(), a, b, zero_guess(), settings);

            EXPECT_EQ(first.x, second.x);
            EXPECT_EQ(first.iterations, second.iterations);
            EXPECT_EQ(first.residual, second.residual);
        }

        TEST_F(Medium_SYCLGmres, ZeroRightHandSideOverwritesAPoisonedGuessWithZero)
        {
            const std::vector<double> a = dominant_matrix(46);
            const std::vector<double> b(K_N, 0.0);
            const Kernels::GmresSettings settings;

            const DeviceSolve got = run_device(queue(), a, b, poisoned_guess(), settings);

            EXPECT_EQ(got.x, zero_guess());
            EXPECT_EQ(got.iterations, 0u);
            EXPECT_EQ(got.residual, 0.0);
        }

        TEST(Large_SYCLGmres, OneGroupMatchesTheReferenceWithinTheToleranceFromANonZeroGuess)
        {
            expect_matches_reference(TestEnvironment::queue(), 41,
                                     seeded_values<double>(K_N, 45), 1);
        }

        TEST(Large_SYCLGmres, ThreeGroupsMatchTheReferenceWithinTheTolerance)
        {
            expect_matches_reference(TestEnvironment::queue(), 47, zero_guess(), K_GRID_GROUPS);
        }

        TEST(Large_SYCLGmres, ThirtyTwoGroupsMatchTheReferenceWithinTheTolerance)
        {
            expect_matches_reference(TestEnvironment::queue(), 51, zero_guess(), 32);
        }
    } // namespace Test
} // namespace SushiBLAS
