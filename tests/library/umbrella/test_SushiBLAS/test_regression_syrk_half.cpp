/**************************************************************************/
/* test_regression_syrk_half.cpp                                          */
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
 * @file test_regression_syrk_half.cpp
 * @brief Tests that SYRK accepts a HALF operand, compared exactly on small integers.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */

#include <vector>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include "sentinel_fixture.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the HALF values of a list of floats. */
            std::vector<sycl::half> halves_of(const std::vector<float>& values)
            {
                std::vector<sycl::half> halves;
                for (const float value : values)
                    halves.push_back(sycl::half(value));
                return halves;
            }
        } // namespace

        /**
         * @brief Tests that SYRK computes the lower triangle of A * A^T from a HALF operand.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_Sentinel, SyrkAcceptsHalfDtype)
        {
            // Rows (1,0,0), (0,1,0), (0,0,1), (1,1,1): every product is a small integer HALF holds.
            auto A = create_initialized_tensor<sycl::half>(
                {4, 3}, halves_of({1, 0, 0,  0, 1, 0,  0, 0, 1,  1, 1, 1}));
            auto C = engine->create_tensor({4, 4}, Core::DataType::Half);
            const float expected[4][4] = {{1, 0, 0, 0}, {0, 1, 0, 0}, {0, 0, 1, 0}, {1, 1, 1, 3}};

            set_mode(ExecutionMode::ForceSYCL);
            SushiBLAS::BLASOps(recorder()).syrk(A, C, Core::Uplo::Lower,
                                                Core::Transpose::NoTrans, 1.0, 0.0);
            recording->run().value();

            sycl::half host[16];
            TestEnvironment::queue().memcpy(host, C.data(), sizeof(host)).wait();
            for (int row = 0; row < 4; ++row)
            {
                for (int column = 0; column <= row; ++column)
                    EXPECT_EQ(expected[row][column], static_cast<float>(host[row * 4 + column]))
                        << "C(" << row << "," << column << ")";
            }
        }
    } // namespace Test
} // namespace SushiBLAS
