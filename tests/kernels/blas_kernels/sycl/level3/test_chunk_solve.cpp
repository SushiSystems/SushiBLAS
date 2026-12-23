/**************************************************************************/
/* test_chunk_solve.cpp                                                   */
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
 * @file test_chunk_solve.cpp
 * @brief Tests that ChunkSolve gives the bits of the serial substitution.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/arithmetic/prepared_divisor.hpp>
#include <SushiBLAS/arithmetic/unit_divisor.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/chunk_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>

#include "substitution_system.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the rows of the systems: the items of the launch.
            constexpr std::int32_t K_ROWS = 64;

            /** @brief Subtracts a term from a running value. */
            struct Subtraction
            {
                /** @brief Subtracts @p term times @p solved from @p sum. */
                void subtract(float& sum, float term, float solved) const noexcept
                {
                    sum -= term * solved;
                }
            };

            /**
             * @brief Solves the first rows of @p system, as many as a sub-group has lanes, on the
             *        first sub-group of a launch.
             */
            template<typename Divisor>
            [[nodiscard]] std::vector<float> chunk_solution(sycl::queue& queue,
                                                            const SubstitutionSystem& system)
            {
                const SharedArray<float> matrix(queue, system.a);
                SharedArray<float> solution(queue, system.b);
                SharedArray<std::int32_t> lanes_run(queue, std::vector<std::int32_t>(1, 0));
                const float* const A = matrix.get();
                float* const x = solution.get();
                std::int32_t* const width = lanes_run.get();
                queue.submit([&](sycl::handler& h)
                {
                    const sycl::local_accessor<float, 1> local(
                        sycl::range<1>(K_ROWS * K_ROWS), h);
                    h.parallel_for(sycl::nd_range<1>{K_ROWS, K_ROWS}, [=](sycl::nd_item<1> item)
                    {
                        const sycl::sub_group lanes = item.get_sub_group();
                        if (lanes.get_group_linear_id() != 0)
                            return;
                        const auto lane = static_cast<std::int32_t>(lanes.get_local_linear_id());
                        for (std::int32_t c = 0; c < lane; ++c)
                            local[lane * K_ROWS + c] = A[lane * K_ROWS + c];
                        const SK::StagedRow<float> row{local, lane * K_ROWS,
                                                       SK::chunk_steps(0, lane)};
                        const Divisor divisor(A[lane * K_ROWS + lane]);
                        x[lane] = SK::ChunkSolve(lanes, row, divisor, Subtraction{}).solved(x[lane]);
                        if (lane == 0)
                            *width = static_cast<std::int32_t>(lanes.get_local_linear_range());
                    });
                }).wait_and_throw();
                std::vector<float> solved = solution.values();
                solved.resize(static_cast<std::size_t>(lanes_run.values().front()));
                return solved;
            }

            /** @brief Compares the chunk of @p system with its serial solution. */
            template<typename Divisor>
            void expect_serial_bits(const SubstitutionSystem& system, bool unit)
            {
                sycl::queue& queue = TestEnvironment::queue();

                const std::vector<float> solved = chunk_solution<Divisor>(queue, system);

                EXPECT_EQ(solved, system.serial_solution(
                                      queue, static_cast<std::int32_t>(solved.size()), unit));
            }
        } // namespace

        /// @brief Tests that a chunk solved by refined quotients has the serial bits.
        TEST(Medium_ChunkSolve, AChunkHasTheBitsOfTheSerialSolve)
        {
            expect_serial_bits<Kernels::PreparedDivisor<float>>({K_ROWS, 1.0F}, false);
        }

        /// @brief Tests that dividends below the reciprocal's range are divided in full.
        TEST(Medium_ChunkSolve, DividendsBelowTheReciprocalsRangeHaveTheSerialBits)
        {
            expect_serial_bits<Kernels::PreparedDivisor<float>>({K_ROWS, 0x1p-100F}, false);
        }

        /// @brief Tests that a unit divisor divides no value.
        TEST(Medium_ChunkSolve, AUnitDivisorSolvesAUnitTriangle)
        {
            expect_serial_bits<Kernels::UnitDivisor<float>>({K_ROWS, 1.0F}, true);
        }
    } // namespace Test
} // namespace SushiBLAS
