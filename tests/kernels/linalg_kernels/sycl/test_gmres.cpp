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
 * @brief Tests that the SYCL GMRES equals the reference bit for bit on the host device.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/tensor_expectations/tolerance_bounds.hpp>

#include <SushiBLAS/linalg_kernels/sycl/gmres.hpp>
#include <SushiBLAS/linalg_kernels/gmres_workspace.hpp>
#include <SushiBLAS/linalg_kernels/reference/gmres.hpp>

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

            /** @brief Returns count fixed pseudo-random values in [-1, 1) from a seed. */
            std::vector<double> values(std::size_t count, unsigned seed)
            {
                std::vector<double> out(count);
                unsigned state = seed * 2654435761u + 1u;
                for (double& v : out)
                {
                    state = state * 1664525u + 1013904223u;
                    v = static_cast<double>(state >> 8) / static_cast<double>(1u << 24) * 2.0 - 1.0;
                }
                return out;
            }

            /** @brief Returns a non-symmetric matrix whose diagonal outweighs each row. */
            std::vector<double> dominant_matrix(unsigned seed)
            {
                std::vector<double> a = values(K_N * K_N, seed);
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
            };

            /** @brief Runs the SYCL solve on @p q from the guess @p x_start. */
            DeviceSolve run_device(sycl::queue& q, const std::vector<double>& a,
                                   const std::vector<double>& b, const std::vector<double>& x_start,
                                   const Kernels::GmresSettings& settings)
            {
                const SharedArray<double> matrix(q, a);
                const SharedArray<double> rhs(q, b);
                SharedArray<double> x(q, x_start);
                SharedArray<std::uint32_t> iterations(q, 1);
                SharedArray<double> residual(q, 1);
                const Kernels::GmresLayout layout(K_N, settings.restart, settings.block_size);
                SharedArray<unsigned char> workspace(q, layout.bytes(sizeof(double)));

                Kernels::SYCL::gmres(q, matrix.get(), rhs.get(), x.get(), iterations.get(),
                                     residual.get(), K_N, settings, workspace.get(), {})
                    .wait();

                DeviceSolve out;
                out.x = x.values();
                out.iterations = iterations.values()[0];
                out.residual = residual.values()[0];
                return out;
            }
        } // namespace

        /** @brief Runs the kernel on the host CPU queue. */
        class Medium_SYCLGmres : public HostDeviceTest
        {

        };

        TEST_F(Medium_SYCLGmres, EqualsTheReferenceFromTheSameNonZeroGuess)
        {
            const std::vector<double> a = dominant_matrix(41);
            const std::vector<double> b = values(K_N, 42);
            const std::vector<double> guess = values(K_N, 45);
            Kernels::GmresSettings settings;
            settings.restart = 4;
            settings.block_size = 3;
            settings.relative_tolerance = K_SOLVE_TOLERANCE;

            std::vector<double> expected = guess;
            std::uint32_t expected_iterations = 0;
            double expected_residual = 0.0;
            Kernels::Reference::gmres(a.data(), b.data(), expected.data(), &expected_iterations,
                                      &expected_residual, K_N, settings);

            const DeviceSolve got = run_device(queue(), a, b, guess, settings);

            EXPECT_LE(got.residual, settings.relative_tolerance);
            EXPECT_EQ(got.iterations, expected_iterations);
            EXPECT_EQ(got.residual, expected_residual);
            EXPECT_EQ(got.x, expected);
        }

        TEST_F(Medium_SYCLGmres, TwoRunsAgreeBitForBit)
        {
            const std::vector<double> a = dominant_matrix(43);
            const std::vector<double> b = values(K_N, 44);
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
    } // namespace Test
} // namespace SushiBLAS
