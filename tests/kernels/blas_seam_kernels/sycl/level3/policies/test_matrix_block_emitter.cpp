/**************************************************************************/
/* test_matrix_block_emitter.cpp                                          */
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
 * @file test_matrix_block_emitter.cpp
 * @brief Tests that the emitters store the sums inside C at their place and drop the others.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_emitter.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Rows of C.
            constexpr int64_t K_M = 5;

            /// @brief Columns of C.
            constexpr int64_t K_N = 3;

            /** @brief Writes each sum it takes into a row-major C. */
            struct RowMajorStore
            {
                /** @brief Writes @p sum at (row, col). */
                void operator()(float* c, int64_t row, int64_t col, float sum) const
                {
                    c[row * K_N + col] = sum;
                }
            };

            using Emitter = Kernels::SYCL::Detail::MatrixBlockEmitter<float, RowMajorStore>;
            using Transposed = Kernels::SYCL::Detail::TransposedEmitter<Emitter>;

            /** @brief Returns C after an emitter took the elements of a 2 x 2 block. */
            template<typename Emit>
            [[nodiscard]] std::vector<float> emitted(const Emit& emit, const std::vector<float>& c)
            {
                emit(0, 0, 1.0f);
                emit(0, 1, 2.0f);
                emit(1, 0, 3.0f);
                emit(1, 1, 4.0f);
                return c;
            }
        } // namespace

        TEST(Small_MatrixBlockEmitter, ASumInsideCIsStoredAndOneOutsideIsDropped)
        {
            std::vector<float> c(static_cast<std::size_t>(K_M * K_N));
            const RowMajorStore store;
            const Emitter emit{store, c.data(), 4, 1, K_M, K_N};

            // Row 5 of C does not exist, so elements (1, 0) and (1, 1) are dropped.
            std::vector<float> expected(static_cast<std::size_t>(K_M * K_N));
            expected[13] = 1.0f;
            expected[14] = 2.0f;
            EXPECT_EQ(emitted(emit, c), expected);
        }

        TEST(Small_MatrixBlockEmitter, ATransposedSumIsStoredAtItsSwappedPlace)
        {
            std::vector<float> c(static_cast<std::size_t>(K_M * K_N));
            const RowMajorStore store;
            const Emitter emit{store, c.data(), 4, 1, K_M, K_N};

            // Element (1, 0) of the transposed block is element (0, 1) of the block.
            std::vector<float> expected(static_cast<std::size_t>(K_M * K_N));
            expected[13] = 1.0f;
            expected[14] = 3.0f;
            EXPECT_EQ(emitted(Transposed{emit}, c), expected);
        }

        TEST(Small_MatrixBlockEmitter, HoldsAsksForTheElementTheCallWouldStore)
        {
            const RowMajorStore store;
            const Emitter emit{store, nullptr, 4, 1, K_M, K_N};

            EXPECT_TRUE(emit.holds(0, 1));
            EXPECT_FALSE(emit.holds(1, 0));
            EXPECT_TRUE(Transposed{emit}.holds(1, 0));
            EXPECT_FALSE(Transposed{emit}.holds(0, 1));
        }
    } // namespace Test
} // namespace SushiBLAS
