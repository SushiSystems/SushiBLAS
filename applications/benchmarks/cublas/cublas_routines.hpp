/**************************************************************************/
/* cublas_routines.hpp                                                    */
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
 * @file cublas_routines.hpp
 * @brief Declares CublasRoutines, the cuBLAS routines of one element type under common names.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <cublas_v2.h>

#include <SushiBLAS/core/common.hpp>

namespace SushiBLAS::CublasReference
{
    /** @brief Holds the bits of one 16-bit float, which C++17 has no type for. */
    struct Half
    {
        std::uint16_t bits; /**< Sign, 5 exponent bits, 10 fraction bits. */
    };

    /** @brief Names the routines, the scalar type and the dtype of one element type. */
    template<typename T>
    struct CublasRoutines;

    /** @brief The GEMM of HALF: 16-bit operands with sums in FLOAT32, as SushiBLAS adds them. */
    template<>
    struct CublasRoutines<Half>
    {
        using Scalar = float; /**< The type of alpha and beta. */

        static constexpr Core::DataType K_DTYPE = Core::DataType::Half;
        static constexpr Half K_ONE = {0x3C00};
        static constexpr Half K_ONE_HALF = {0x3800};
        static constexpr Half K_ZERO = {0x0000};

        /** @brief Runs C = alpha op(A) op(B) + beta C, with the parameters of cublasSgemm. */
        static cublasStatus_t gemm(cublasHandle_t handle, cublasOperation_t op_a,
                                   cublasOperation_t op_b, int m, int n, int k, const float* alpha,
                                   const Half* a, int lda, const Half* b, int ldb,
                                   const float* beta, Half* c, int ldc)
        {
            return cublasGemmEx(handle, op_a, op_b, m, n, k, alpha, a, CUDA_R_16F, lda, b,
                                CUDA_R_16F, ldb, beta, c, CUDA_R_16F, ldc, CUBLAS_COMPUTE_32F,
                                CUBLAS_GEMM_DEFAULT);
        }
    };

    /** @brief The routines of FLOAT32. */
    template<>
    struct CublasRoutines<float>
    {
        using Scalar = float; /**< The type of alpha and beta. */

        static constexpr Core::DataType K_DTYPE = Core::DataType::Float32;
        static constexpr float K_ONE = 1.0f;
        static constexpr float K_ONE_HALF = 0.5f;
        static constexpr float K_ZERO = 0.0f;

        static constexpr auto axpy = &cublasSaxpy;
        static constexpr auto copy = &cublasScopy;
        static constexpr auto scal = &cublasSscal;
        static constexpr auto swap = &cublasSswap;
        static constexpr auto rot = &cublasSrot;
        static constexpr auto dot = &cublasSdot;
        static constexpr auto nrm2 = &cublasSnrm2;
        static constexpr auto asum = &cublasSasum;
        static constexpr auto iamax = &cublasIsamax;

        static constexpr auto gemv = &cublasSgemv;
        static constexpr auto gbmv = &cublasSgbmv;
        static constexpr auto symv = &cublasSsymv;
        static constexpr auto sbmv = &cublasSsbmv;
        static constexpr auto spmv = &cublasSspmv;
        static constexpr auto trmv = &cublasStrmv;
        static constexpr auto tbmv = &cublasStbmv;
        static constexpr auto tpmv = &cublasStpmv;
        static constexpr auto trsv = &cublasStrsv;
        static constexpr auto tbsv = &cublasStbsv;
        static constexpr auto tpsv = &cublasStpsv;
        static constexpr auto ger = &cublasSger;
        static constexpr auto syr = &cublasSsyr;
        static constexpr auto syr2 = &cublasSsyr2;
        static constexpr auto spr = &cublasSspr;
        static constexpr auto spr2 = &cublasSspr2;

        static constexpr auto gemm = &cublasSgemm;
        static constexpr auto symm = &cublasSsymm;
        static constexpr auto syrk = &cublasSsyrk;
        static constexpr auto syr2k = &cublasSsyr2k;
        static constexpr auto trsm = &cublasStrsm;
    };

    /** @brief The routines of FLOAT64. */
    template<>
    struct CublasRoutines<double>
    {
        using Scalar = double; /**< The type of alpha and beta. */

        static constexpr Core::DataType K_DTYPE = Core::DataType::Float64;
        static constexpr double K_ONE = 1.0;
        static constexpr double K_ONE_HALF = 0.5;
        static constexpr double K_ZERO = 0.0;

        static constexpr auto axpy = &cublasDaxpy;
        static constexpr auto copy = &cublasDcopy;
        static constexpr auto scal = &cublasDscal;
        static constexpr auto swap = &cublasDswap;
        static constexpr auto rot = &cublasDrot;
        static constexpr auto dot = &cublasDdot;
        static constexpr auto nrm2 = &cublasDnrm2;
        static constexpr auto asum = &cublasDasum;
        static constexpr auto iamax = &cublasIdamax;

        static constexpr auto gemv = &cublasDgemv;
        static constexpr auto gbmv = &cublasDgbmv;
        static constexpr auto symv = &cublasDsymv;
        static constexpr auto sbmv = &cublasDsbmv;
        static constexpr auto spmv = &cublasDspmv;
        static constexpr auto trmv = &cublasDtrmv;
        static constexpr auto tbmv = &cublasDtbmv;
        static constexpr auto tpmv = &cublasDtpmv;
        static constexpr auto trsv = &cublasDtrsv;
        static constexpr auto tbsv = &cublasDtbsv;
        static constexpr auto tpsv = &cublasDtpsv;
        static constexpr auto ger = &cublasDger;
        static constexpr auto syr = &cublasDsyr;
        static constexpr auto syr2 = &cublasDsyr2;
        static constexpr auto spr = &cublasDspr;
        static constexpr auto spr2 = &cublasDspr2;

        static constexpr auto gemm = &cublasDgemm;
        static constexpr auto symm = &cublasDsymm;
        static constexpr auto syrk = &cublasDsyrk;
        static constexpr auto syr2k = &cublasDsyr2k;
        static constexpr auto trsm = &cublasDtrsm;
    };

    /** @brief The routines of COMPLEX32, two FLOAT32 an element. */
    template<>
    struct CublasRoutines<cuFloatComplex>
    {
        using Real = float; /**< The type of a scale that has no imaginary part. */

        static constexpr Core::DataType K_DTYPE = Core::DataType::Complex32;

        /** @brief Returns the element of a real value. */
        [[nodiscard]] static cuFloatComplex element(double value) noexcept
        {
            return cuFloatComplex{static_cast<float>(value), 0.0f};
        }

        static constexpr auto hemm = &cublasChemm;
        static constexpr auto herk = &cublasCherk;
        static constexpr auto her2k = &cublasCher2k;
        static constexpr auto gemv = &cublasCgemv;
        static constexpr auto hemv = &cublasChemv;
        static constexpr auto her = &cublasCher;
        static constexpr auto her2 = &cublasCher2;
    };

    /** @brief The routines of COMPLEX64, two FLOAT64 an element. */
    template<>
    struct CublasRoutines<cuDoubleComplex>
    {
        using Real = double; /**< The type of a scale that has no imaginary part. */

        static constexpr Core::DataType K_DTYPE = Core::DataType::Complex64;

        /** @brief Returns the element of a real value. */
        [[nodiscard]] static cuDoubleComplex element(double value) noexcept
        {
            return cuDoubleComplex{value, 0.0};
        }

        static constexpr auto hemm = &cublasZhemm;
        static constexpr auto herk = &cublasZherk;
        static constexpr auto her2k = &cublasZher2k;
        static constexpr auto gemv = &cublasZgemv;
        static constexpr auto hemv = &cublasZhemv;
        static constexpr auto her = &cublasZher;
        static constexpr auto her2 = &cublasZher2;
    };
} // namespace SushiBLAS::CublasReference
