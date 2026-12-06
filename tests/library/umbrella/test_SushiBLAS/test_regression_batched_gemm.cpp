/**************************************************************************/
/* test_regression_batched_gemm.cpp                                       */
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
 * @file test_regression_batched_gemm.cpp
 * @brief Tests that a batched GEMM reads one slice per batch element, compared exactly.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <string>
#include <vector>

#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>

#include "sentinel_fixture.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief One batched GEMM: a layout, a mode and the hand-computed operands and product. */
            struct BatchedRow
            {
                /** @brief The row name, which gtest takes as the suffix of the test. */
                std::string name;

                /** @brief The layout the engine is rebuilt with. */
                Core::Layout layout;

                /** @brief The mode the row runs under. */
                ExecutionMode mode;

                /** @brief The three A slices, flat. */
                std::vector<float> a;

                /** @brief The three B slices, flat. */
                std::vector<float> b;

                /** @brief The three C slices, flat. */
                std::vector<float> expected;
            };

            /** @brief Returns one row per layout and per kernel mode. */
            std::vector<BatchedRow> batched_rows()
            {
                const std::vector<float> a{1, 0, 0, 1,   2, 0, 0, 2,   3, 0, 0, 3};
                const std::vector<float> row_b{1, 2, 3, 4,   2, 3, 4, 5,   3, 4, 5, 6};
                const std::vector<float> row_c{1, 2, 3, 4,   4, 6, 8, 10,  9, 12, 15, 18};
                const std::vector<float> column_b{1, 3, 2, 4,   2, 4, 3, 5,   3, 5, 4, 6};
                const std::vector<float> column_c{1, 3, 2, 4,   4, 8, 6, 10,  9, 15, 12, 18};

                std::vector<BatchedRow> rows;
                for (const ModeRow& mode : kernel_modes())
                {
                    rows.push_back({"RowMajor_" + mode.name, Core::Layout::RowMajor, mode.mode,
                                    a, row_b, row_c});
                    rows.push_back({"ColumnMajor_" + mode.name, Core::Layout::ColumnMajor,
                                    mode.mode, a, column_b, column_c});
                }
                return rows;
            }

            /** @brief Names a batched row by its name. */
            std::string batched_row_name(const ::testing::TestParamInfo<BatchedRow>& info)
            {
                return info.param.name;
            }
        } // namespace

        /// @brief Runs the batched GEMM under one layout and one kernel mode per row.
        class Medium_SentinelBatched : public Medium_Sentinel,
                                       public ::testing::WithParamInterface<BatchedRow> {};

        /**
         * @brief Tests that a batched GEMM reads a distinct slice per batch element.
         * @see tests/library/umbrella/README.md
         */
        TEST_P(Medium_SentinelBatched, BatchedGemmAdvancesEveryBatchSlice)
        {
            const BatchedRow& row = GetParam();
            reinit_engine(row.layout);

            auto A = create_initialized_tensor<float>({3, 2, 2}, row.a);
            auto B = create_initialized_tensor<float>({3, 2, 2}, row.b);
            auto C = engine->create_tensor({3, 2, 2}, Core::DataType::Float32);

            // The batch axis is the slowest-varying one whatever the layout says.
            EXPECT_EQ(4, A.strides[0]) << "batch stride must be m*k, not 1.";
            EXPECT_EQ(4, B.strides[0]);
            EXPECT_EQ(4, C.strides[0]);
            EXPECT_TRUE(A.is_contiguous()) << "is_contiguous must agree with the layout rule.";

            set_mode(row.mode);
            SushiBLAS::BLASOps(recorder()).gemm(A, B, C);
            recording->run().value();

            expect_tensor_equal(C, row.expected);
        }

        INSTANTIATE_TEST_SUITE_P(Rows, Medium_SentinelBatched,
                                 ::testing::ValuesIn(batched_rows()), batched_row_name);
    } // namespace Test
} // namespace SushiBLAS
