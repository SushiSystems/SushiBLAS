/**************************************************************************/
/* test_gemm_fused_epilogue.cpp                                           */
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
 * @file test_gemm_fused_epilogue.cpp
 * @brief Tests that one epilogue of two biases and a clamp is fused into the store of a gemm.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/blas/dispatch.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "blas_rows.hpp"
#include "gemm_seam_fixtures.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace SushiRuntime::Literals;
        using Core::DataType;
        using Core::Layout;
        using Core::Transpose;

        /**
         * @brief A deliberately non-trivial epilogue: two broadcasts and a clamp.
         *
         * The per-row and per-column terms prove both coordinates reach the functor, and the
         * clamp makes it non-linear, so it cannot be absorbed into alpha or beta.
         */
        struct BiasReLUEpilogue
        {
            /** @brief One value per row of C, broadcast across its columns. */
            const float* row_bias;

            /** @brief One value per column of C, broadcast down its rows. */
            const float* col_bias;

            /**
             * @brief Adds both biases to value and clamps the result at zero.
             * @return max(value + row_bias[row] + col_bias[col], 0).
             */
            template<typename T>
            [[nodiscard]] T operator()(T value, int64_t row, int64_t col) const noexcept
            {
                const T biased = value + static_cast<T>(row_bias[row]) + static_cast<T>(col_bias[col]);
                return biased > T(0) ? biased : T(0);
            }
        };

        /** @brief Starts the device engine of the fused epilogue tests over the shared operands. */
        class GemmFusedValues : public BlasEngineStart, protected GemmSeamData
        {

        };

        /** @brief Runs the fused epilogue once per kernel, in the row-major layout. */
        class Medium_GemmEpilogueModes : public BlasRowCase<GemmFusedValues, NoAxis>
        {

        };

        TEST_P(Medium_GemmEpilogueModes, ExecuteGemmFusesBiasBroadcastAndReLU)
        {
            auto A = create_initialized_tensor<float>({3, 2}, a_values());
            auto B = create_initialized_tensor<float>({2, 3}, b_values());
            auto C = engine->create_tensor({3, 3}, DataType::Float32);
            auto row_bias = create_initialized_tensor<float>({3}, {0.0f, -6.0f, 5.0f});
            auto col_bias = create_initialized_tensor<float>({3}, {1.0f, -8.0f, 3.0f});
            const BiasReLUEpilogue epilogue{row_bias.data_as<float>(), col_bias.data_as<float>()};

            Dispatch::execute_gemm(recorder(), A, B, C, Transpose::NoTrans, Transpose::NoTrans,
                                   1.0, 0.0, "test.gemm_bias_relu", "test.gemm_bias_relu"_op,
                                   epilogue);
            recording->run().value();

            expect_tensor_equal(C, expected());
        }

        namespace
        {
            /** @brief Returns the row-major rows of the float suites that run one kernel each. */
            [[nodiscard]] std::vector<Row<NoAxis>> kernel_rows()
            {
                std::vector<Row<NoAxis>> rows;
                for (const Row<NoAxis>& row :
                     plain_rows({DataType::Float32},
                                {ExecutionMode::ForceSYCL, ExecutionMode::ForceReference}))
                    if (row.layout == Layout::RowMajor)
                        rows.push_back(row);
                return rows;
            }
        } // namespace

        INSTANTIATE_TEST_SUITE_P(
            , Medium_GemmEpilogueModes, ::testing::ValuesIn(kernel_rows()), row_name<NoAxis>);

        /** @brief Holds the direct call to the SYCL GEMM with an epilogue. */
        class Medium_GEMMFusedKernelTest : public BlasEngineStart
        {
        };

        TEST_F(Medium_GEMMFusedKernelTest, EpilogueFusesBiasAndReLUIntoTheStore)
        {
            // 2*(A*B), plus both biases, clamped at 0.
            auto A = create_initialized_tensor<float>({2, 2}, {1, 2, 3, 4});
            auto B = create_initialized_tensor<float>({2, 3}, {1, 0, -1, 0, 1, -1});
            auto C = engine->create_tensor({2, 3}, DataType::Float32);
            auto row_bias = create_initialized_tensor<float>({2}, {0.0f, 1.0f});
            auto col_bias = create_initialized_tensor<float>({3}, {0.5f, -1.0f, 5.0f});

            const BiasReLUEpilogue epilogue{static_cast<const float*>(row_bias.data()),
                                            static_cast<const float*>(col_bias.data())};

            Kernels::SYCL::gemm<float>(
                TestEnvironment::queue(), Layout::RowMajor, Transpose::NoTrans, Transpose::NoTrans,
                2, 3, 2, 2.0f, static_cast<const float*>(A.data()), 2, 0,
                static_cast<const float*>(B.data()), 3, 0, 0.0f, static_cast<float*>(C.data()), 3, 0,
                1, {}, epilogue).wait();

            expect_tensor_equal(C, std::vector<float>{2.5f, 3.0f, 0.0f, 7.5f, 8.0f, 0.0f});
        }
    } // namespace Test
} // namespace SushiBLAS
