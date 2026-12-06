/**************************************************************************/
/* test_regression_gemm_column_major.cpp                                  */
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
 * @file test_regression_gemm_column_major.cpp
 * @brief Tests that a column-major GEMM reads its operands by column stride, compared exactly.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <vector>

#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/common.hpp>

#include "sentinel_fixture.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Runs a sentinel under one kernel mode per row.
        class Medium_SentinelModes : public Medium_Sentinel,
                                     public ::testing::WithParamInterface<ModeRow> {};

        /**
         * @brief Tests that a column-major GEMM indexes A and B by column stride.
         * @see tests/library/umbrella/README.md
         */
        TEST_P(Medium_SentinelModes, GemmColumnMajorOperandsUseColumnStrides)
        {
            reinit_engine(Core::Layout::ColumnMajor);

            auto A = create_initialized_tensor<float>({3, 2}, {1, 3, 5, 2, 4, 6});
            auto B = create_initialized_tensor<float>({2, 2}, {1, 1, 0, 1});
            auto C = engine->create_tensor({3, 2}, Core::DataType::Float32);

            set_mode(GetParam().mode);
            SushiBLAS::BLASOps(recorder()).gemm(A, B, C);
            recording->run().value();

            expect_tensor_equal(C, std::vector<float>{3, 7, 11, 2, 4, 6});
        }

        INSTANTIATE_TEST_SUITE_P(Modes, Medium_SentinelModes,
                                 ::testing::ValuesIn(kernel_modes()), mode_row_name);
    } // namespace Test
} // namespace SushiBLAS
