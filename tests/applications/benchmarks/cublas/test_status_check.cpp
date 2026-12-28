/**************************************************************************/
/* test_status_check.cpp                                                  */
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
 * @file test_status_check.cpp
 * @brief Tests that a refused CUDA or cuBLAS call ends in an exception that names it.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/cublas/README.md
 */

#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <status_check.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Returns what check() throws for a status, up to the colon; empty when nothing. */
        template<typename Status>
        [[nodiscard]] std::string refused_call(Status status, const char* call)
        {
            try
            {
                CublasReference::check(status, call);
            }
            catch (const std::runtime_error& error)
            {
                const std::string message = error.what();
                return message.substr(0, message.find(':'));
            }
            return {};
        }

        TEST(Small_CublasStatusCheck, ASucceedingCallThrowsNothing)
        {
            EXPECT_EQ(refused_call(CUBLAS_STATUS_SUCCESS, "cublasSgemm"), "");
            EXPECT_EQ(refused_call(cudaSuccess, "cudaMalloc"), "");
        }

        TEST(Small_CublasStatusCheck, ARefusedCublasCallThrowsItsName)
        {
            EXPECT_EQ(refused_call(CUBLAS_STATUS_INVALID_VALUE, "cublasSgemm"), "cublasSgemm");
        }

        TEST(Small_CublasStatusCheck, ARefusedCudaCallThrowsItsName)
        {
            EXPECT_EQ(refused_call(cudaErrorMemoryAllocation, "cudaMalloc"), "cudaMalloc");
        }
    } // namespace Test
} // namespace SushiBLAS
