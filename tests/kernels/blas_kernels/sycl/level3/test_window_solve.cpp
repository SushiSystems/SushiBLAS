/**************************************************************************/
/* test_window_solve.cpp                                                  */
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
 * @file test_window_solve.cpp
 * @brief Tests that solve_window gives the bits of the serial substitution.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/prepared_divisor.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/window_solve.hpp>

#include "substitution_system.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the items of the window, two chunks of a 32-lane sub-group.
            constexpr std::int32_t K_ITEMS = 64;

            /** @brief Subtracts a term from a running value. */
            struct Subtraction
            {
                /** @brief Subtracts @p term times @p solved from @p sum. */
                void subtract(float& sum, float term, float solved) const noexcept
                {
                    sum -= term * solved;
                }
            };

            /** @brief Solves the first @p rows rows of @p system as one window of K_ITEMS items. */
            [[nodiscard]] std::vector<float> window_solution(sycl::queue& queue,
                                                             const SubstitutionSystem& system,
                                                             std::int32_t rows)
            {
                const SharedArray<float> matrix(queue, system.a);
                SharedArray<float> solution(queue, system.b);
                const float* const A = matrix.get();
                float* const x = solution.get();
                queue.submit([&](sycl::handler& h)
                {
                    const sycl::local_accessor<float, 1> local(
                        sycl::range<1>((K_ITEMS + 1) * K_ITEMS), h);
                    h.parallel_for(sycl::nd_range<1>{K_ITEMS, K_ITEMS}, [=](sycl::nd_item<1> item)
                    {
                        const auto r = static_cast<std::int32_t>(item.get_local_id(0));
                        const bool owns = r < rows;
                        for (std::int32_t c = 0; owns && c < r; ++c)
                            local[r * K_ITEMS + c] = A[r * K_ITEMS + c];
                        const SK::StagedRow<float> row{local, r * K_ITEMS,
                                                       owns ? SK::chunk_steps(0, r) : 0U};
                        const Kernels::PreparedDivisor<float> divisor(
                            owns ? A[r * K_ITEMS + r] : 1.0F);
                        const float solved =
                            SK::solve_window(item, row, K_ITEMS * K_ITEMS, rows, divisor,
                                             Subtraction{}, owns ? x[r] : 0.0F);
                        if (owns)
                            x[r] = solved;
                    });
                }).wait_and_throw();
                std::vector<float> solved = solution.values();
                solved.resize(static_cast<std::size_t>(rows));
                return solved;
            }

            /** @brief Compares a window of @p rows rows with the serial solution. */
            void expect_serial_bits(std::int32_t rows)
            {
                sycl::queue& queue = TestEnvironment::queue();
                const SubstitutionSystem system(K_ITEMS, 1.0F);

                EXPECT_EQ(window_solution(queue, system, rows),
                          system.serial_solution(queue, rows, false));
            }
        } // namespace

        /// @brief Tests that a full window has the serial bits.
        TEST(Medium_WindowSolve, AFullWindowHasTheBitsOfTheSerialSolve)
        {
            expect_serial_bits(K_ITEMS);
        }

        /// @brief Tests that a window whose last rows hold no unknown has the serial bits.
        TEST(Medium_WindowSolve, APartialWindowHasTheBitsOfTheSerialSolve)
        {
            expect_serial_bits(41);
        }
    } // namespace Test
} // namespace SushiBLAS
