/**************************************************************************/
/* test_gemm_staging.cpp                                                  */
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
 * @file test_gemm_staging.cpp
 * @brief Tests the operand reads of the GEMM staging layer on the host.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Rows of the matrix the cases read.
            constexpr int64_t K_ROWS = 2;

            /// @brief Columns of the matrix the cases read.
            constexpr int64_t K_COLS = 3;

            /// @brief The matrix, row-major, element (r, c) holding 10 * r + c.
            constexpr double K_MATRIX[K_ROWS * K_COLS] = {0.0, 1.0, 2.0, 10.0, 11.0, 12.0};
        } // namespace

        TEST(Small_GemmStaging, AnElementInsideTheMatrixIsRead)
        {
            const Kernels::OperandAccess access{K_COLS, 1, false};

            EXPECT_EQ(Kernels::SYCL::Detail::load_operand<double>(K_MATRIX, 1, 2, K_ROWS, K_COLS,
                                                                  access),
                      12.0);
        }

        TEST(Small_GemmStaging, AnElementPastTheLastRowOrColumnIsZero)
        {
            const Kernels::OperandAccess access{K_COLS, 1, false};

            EXPECT_EQ(Kernels::SYCL::Detail::load_operand<double>(K_MATRIX, K_ROWS, 0, K_ROWS,
                                                                  K_COLS, access),
                      0.0);
            EXPECT_EQ(Kernels::SYCL::Detail::load_operand<double>(K_MATRIX, 0, K_COLS, K_ROWS,
                                                                  K_COLS, access),
                      0.0);
        }

        TEST(Small_GemmStaging, OnlyAStepOfOneAlongTheAxisIsContiguous)
        {
            const Kernels::OperandAccess row_major{K_COLS, 1, false};
            const Kernels::OperandAccess column_major{1, K_ROWS, false};

            EXPECT_TRUE(Kernels::SYCL::Detail::has_contiguous_rows(row_major));
            EXPECT_FALSE(Kernels::SYCL::Detail::has_contiguous_columns(row_major));
            EXPECT_TRUE(Kernels::SYCL::Detail::has_contiguous_columns(column_major));
            EXPECT_FALSE(Kernels::SYCL::Detail::has_contiguous_rows(column_major));
        }
    } // namespace Test
} // namespace SushiBLAS
