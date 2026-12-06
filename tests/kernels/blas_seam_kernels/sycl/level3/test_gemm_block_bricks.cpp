/**************************************************************************/
/* test_gemm_block_bricks.cpp                                             */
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
 * @file test_gemm_block_bricks.cpp
 * @brief Tests that clear_block, outer_product_add and store_block give the values of a host loop, rolled and unrolled.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_block_bricks.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Bricks = Kernels::SYCL::Detail;

            /// @brief Rows of the register blocks below.
            constexpr int K_ROWS = 2;

            /// @brief Columns of the register blocks below.
            constexpr int K_COLS = 3;

            /** @brief Writes each value it receives into a row-major C of a fixed width. */
            struct RowMajorStore
            {
                /** @brief Writes value at (row, col). */
                void operator()(float* c, int64_t row, int64_t col, float value) const
                {
                    c[row * width + col] = value;
                }

                /** @brief Holds the columns of C. */
                int64_t width;
            };

            /** @brief Returns the block of sevens cleared by clear_block, row by row. */
            template<bool Unroll>
            [[nodiscard]] std::vector<float> cleared_block()
            {
                float acc[K_ROWS][K_COLS] = {{7.0F, 7.0F, 7.0F}, {7.0F, 7.0F, 7.0F}};

                Bricks::clear_block<Unroll>(acc);

                return {acc[0][0], acc[0][1], acc[0][2], acc[1][0], acc[1][1], acc[1][2]};
            }

            /** @brief Returns the block {{1, 2, 3}, {4, 5, 6}} after adding the outer product of {2, 3} and {1, 10, 100}. */
            template<bool Unroll>
            [[nodiscard]] std::vector<float> accumulated_block()
            {
                float acc[K_ROWS][K_COLS] = {{1.0F, 2.0F, 3.0F}, {4.0F, 5.0F, 6.0F}};
                const int reg_a[K_ROWS] = {2, 3};
                const int reg_b[K_COLS] = {1, 10, 100};

                Bricks::outer_product_add<Unroll>(acc, reg_a, reg_b);

                return {acc[0][0], acc[0][1], acc[0][2], acc[1][0], acc[1][1], acc[1][2]};
            }

            /**
             * @brief Returns the m x n row-major C a 2 x 3 block stores into when its origin is (row0, col0).
             *
             * Element (ii, jj) of the block holds 10 * (ii + 1) + jj + 1.
             */
            template<bool Unroll>
            [[nodiscard]] std::vector<float> stored_block(int64_t row0, int64_t col0, int64_t m,
                                                          int64_t n)
            {
                std::vector<float> c(static_cast<std::size_t>(m * n), 0.0F);
                const auto row_of = [row0](int ii) { return row0 + ii; };
                const auto col_of = [col0](int jj) { return col0 + jj; };
                const auto value_of = [](int ii, int jj)
                {
                    return static_cast<float>(10 * (ii + 1) + jj + 1);
                };

                Bricks::store_block<Unroll, K_ROWS, K_COLS>(RowMajorStore{n}, c.data(), m, n, row_of,
                                                            col_of, value_of);

                return c;
            }
        } // namespace

        TEST(Small_GemmBlockBricks, ClearBlockSetsEveryAccumulatorToZero)
        {
            const std::vector<float> zeros(6, 0.0F);

            EXPECT_EQ(cleared_block<false>(), zeros);
            EXPECT_EQ(cleared_block<true>(), zeros);
        }

        TEST(Small_GemmBlockBricks, OuterProductAddAddsTheProductOfTheRowAndColumnRegistersToEachElement)
        {
            // Row 0 adds 2 * {1, 10, 100}, row 1 adds 3 * {1, 10, 100}.
            const std::vector<float> expected = {3.0F, 22.0F, 203.0F, 7.0F, 35.0F, 306.0F};

            EXPECT_EQ(accumulated_block<false>(), expected);
            EXPECT_EQ(accumulated_block<true>(), expected);
        }

        TEST(Small_GemmBlockBricks, StoreBlockHandsEveryElementOfABlockInsideCToTheStore)
        {
            const std::vector<float> expected = {11.0F, 12.0F, 13.0F, 21.0F, 22.0F, 23.0F};

            EXPECT_EQ(stored_block<false>(0, 0, 2, 3), expected);
            EXPECT_EQ(stored_block<true>(0, 0, 2, 3), expected);
        }

        TEST(Small_GemmBlockBricks, StoreBlockSkipsTheRowsAndColumnsPastTheEdgeOfC)
        {
            // From (2, 3) of a 3 x 5 C only elements (0, 0) and (0, 1) land, at offsets 13 and 14.
            std::vector<float> expected(15, 0.0F);
            expected[13] = 11.0F;
            expected[14] = 12.0F;

            EXPECT_EQ(stored_block<false>(2, 3, 3, 5), expected);
            EXPECT_EQ(stored_block<true>(2, 3, 3, 5), expected);
        }
    } // namespace Test
} // namespace SushiBLAS
