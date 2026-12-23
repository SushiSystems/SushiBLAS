/**************************************************************************/
/* test_chunk_subtraction.cpp                                             */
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
 * @file test_chunk_subtraction.cpp
 * @brief Tests that subtract_chunk subtracts the terms a row holds and no other.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/chunk_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the steps of the chunk, no multiple of a batch of reads.
            constexpr std::int32_t K_WIDTH = 20;

            /** @brief Subtracts a term from a running value. */
            struct Subtraction
            {
                /** @brief Subtracts @p term times @p solved from @p sum. */
                void subtract(double& sum, double term, double solved) const noexcept
                {
                    sum -= term * solved;
                }
            };
        } // namespace

        /// @brief Tests that steps 0, 9 and 19 are subtracted and NaN terms elsewhere are not read.
        TEST(Medium_ChunkSubtraction, SubtractsTheTermsOfTheStepsTheRowHolds)
        {
            sycl::queue& queue = TestEnvironment::queue();
            SharedArray<double> result(queue, std::vector<double>(1, 100.0));
            double* const sum = result.get();
            constexpr std::uint64_t K_STEPS = (1U << 0) | (1U << 9) | (1U << 19);

            queue.submit([&](sycl::handler& h)
            {
                const sycl::local_accessor<double, 1> local(sycl::range<1>(2 * K_WIDTH), h);
                h.parallel_for(sycl::nd_range<1>{1, 1}, [=](sycl::nd_item<1>)
                {
                    for (std::int32_t c = 0; c < K_WIDTH; ++c)
                    {
                        const bool held = ((K_STEPS >> c) & 1U) != 0U;
                        local[c] = held ? 2.0 : std::numeric_limits<double>::quiet_NaN();
                        local[K_WIDTH + c] = static_cast<double>(c + 1);
                    }
                    *sum = SK::subtract_chunk(SK::StagedRow<double>{local, 0, K_STEPS}, K_WIDTH,
                                              K_WIDTH, Subtraction{}, *sum);
                });
            }).wait_and_throw();

            // 100 - 2 * (1 + 10 + 20).
            EXPECT_EQ(result.values().front(), 38.0);
        }
    } // namespace Test
} // namespace SushiBLAS
