/**************************************************************************/
/* test_gemm_declared_epilogue.cpp                                        */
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
 * @file test_gemm_declared_epilogue.cpp
 * @brief Tests gemm through its public seam: the identity, a bare functor and declared operands.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <stdexcept>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/blas/dispatch.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/channel_bias_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/io/io.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>

#include "blas_rows.hpp"
#include "gemm_seam_fixtures.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace SushiRuntime::Literals;
        using Core::DataType;
        using Core::Transpose;

        /** @brief Starts the device engine of the fused seam tests over their data. */
        class GemmSeamValues : public BlasEngineStart, protected GemmSeamData
        {

        };

        /** @brief Runs the fused seam and the dependency probes on the default engine. */
        class Medium_GEMMSeamTest : public GemmSeamValues
        {

        };

        TEST_F(Medium_GEMMSeamTest, ExecuteGemmWithTheIdentityEpilogueIsPlainGemm)
        {
            // Level3::gemm is the seam with the identity.
            auto A = engine->create_tensor({13, 7}, DataType::Float32);
            auto B = engine->create_tensor({7, 11}, DataType::Float32);
            auto via_api = engine->create_tensor({13, 11}, DataType::Float32);
            auto via_seam = engine->create_tensor({13, 11}, DataType::Float32);
            fill_random<float>(A);
            fill_random<float>(B);

            SushiBLAS::BLASOps(recorder()).gemm(A, B, via_api, Transpose::NoTrans,
                                                Transpose::NoTrans, 1.5, 0.0);
            Dispatch::execute_gemm(recorder(), A, B, via_seam, Transpose::NoTrans,
                                   Transpose::NoTrans, 1.5, 0.0, "test.gemm_identity",
                                   "test.gemm_identity"_op, Kernels::GemmIdentityEpilogue{});
            recording->run().value();

            expect_tensor_equal(via_seam, SushiBLAS::IO().to_vector<float>(via_api));
        }

        TEST_F(Medium_GEMMSeamTest, DeclaringOperandsChangesNoArithmetic)
        {
            // Both spellings must agree to the bit.
            auto A = create_initialized_tensor<float>({3, 2}, a_values());
            auto B = create_initialized_tensor<float>({2, 3}, b_values());
            auto bias = create_initialized_tensor<float>({3}, {1.0f, -8.0f, 3.0f});
            auto bare = engine->create_tensor({3, 3}, DataType::Float32);
            auto declared = engine->create_tensor({3, 3}, DataType::Float32);

            set_mode(ExecutionMode::ForceSYCL);
            Dispatch::execute_gemm(recorder(), A, B, bare, Transpose::NoTrans, Transpose::NoTrans,
                                   1.0, 0.0, "test.gemm_bias_bare", "test.gemm_bias_bare"_op,
                                   Kernels::ChannelBiasEpilogue{bias.data_as<float>(), 0, 1});
            Dispatch::execute_gemm(recorder(), A, B, declared, Transpose::NoTrans,
                                   Transpose::NoTrans, 1.0, 0.0, "test.gemm_bias_declared",
                                   "test.gemm_bias_declared"_op,
                                   Dispatch::gemm_epilogue(BiasColumnEpilogue{}).reads(bias));
            recording->run().value();

            // A*B = [[1,2,3], [4,5,6], [5,7,9]] plus the column bias [1, -8, 3].
            expect_tensor_equal(declared, std::vector<float>{2, -6, 6,
                                                             5, -3, 9,
                                                             6, -1, 12});
            expect_tensor_equal(declared, SushiBLAS::IO().to_vector<float>(bare));
        }

        TEST_F(Medium_GEMMSeamTest, DeclaringAnOperandWithNoStorageIsRefused)
        {
            // A base-less region orders against nothing.
            Tensor nothing;

            EXPECT_THROW(
                static_cast<void>(Dispatch::gemm_epilogue(BiasColumnEpilogue{}).reads(nothing)),
                std::invalid_argument);
            EXPECT_THROW(
                static_cast<void>(Dispatch::gemm_epilogue(BiasColumnEpilogue{}).writes(nothing)),
                std::invalid_argument);
        }
    } // namespace Test
} // namespace SushiBLAS
