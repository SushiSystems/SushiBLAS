/**************************************************************************/
/* product_burst.hpp                                                      */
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
 * @file product_burst.hpp
 * @brief Declares ProductBurst, the work that brings the GPU to its full speed.
 * @author Mustafa Garip
 */

#pragma once

#include <cublas_v2.h>
#include <cuda_runtime.h>

#include <SushiBLAS/benchmark_harness/steady_clock.hpp>

#include "cublas_handle.hpp"
#include "cuda_array.hpp"
#include "status_check.hpp"

namespace SushiBLAS::CublasReference
{
    /** @brief Runs a fixed number of FLOAT32 products, about 20 ms of them on an RTX 3080 Ti. */
    class ProductBurst final
    {
        public:
            /** @brief Makes the operands; the handle outlives this object. */
            explicit ProductBurst(const CublasHandle& handle)
                : handle_(handle.get()), a_(K_ORDER * K_ORDER, 1.0f), b_(K_ORDER * K_ORDER, 0.5f),
                  c_(K_ORDER * K_ORDER, 0.0f)
            {

            }

            /** @brief Runs the products, waits for them and returns the seconds they took. */
            [[nodiscard]] double run() const
            {
                constexpr float K_ALPHA = 1.0f;
                constexpr float K_BETA = 0.0f;
                const Bench::SteadyClock clock;
                const double begun = clock();
                for (int i = 0; i < K_PRODUCTS; ++i)
                    check(cublasSgemm(handle_, CUBLAS_OP_N, CUBLAS_OP_N, K_ORDER, K_ORDER, K_ORDER,
                                      &K_ALPHA, a_.data(), K_ORDER, b_.data(), K_ORDER, &K_BETA,
                                      c_.data(), K_ORDER),
                          "cublasSgemm");
                check(cudaDeviceSynchronize(), "cudaDeviceSynchronize");
                return clock() - begun;
            }

        private:
            /// @brief The order of the square operands.
            static constexpr int K_ORDER = 2048;

            /// @brief The products of one burst.
            static constexpr int K_PRODUCTS = 25;

            /// @brief The handle the products run on; not owned.
            cublasHandle_t handle_;

            /// @brief The left operand.
            CudaArray<float> a_;

            /// @brief The right operand.
            CudaArray<float> b_;

            /// @brief The result.
            CudaArray<float> c_;
    };
} // namespace SushiBLAS::CublasReference
