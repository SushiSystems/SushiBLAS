/**************************************************************************/
/* prebuilt_products.hpp                                                  */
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
 * @file prebuilt_products.hpp
 * @brief Lists the products whose executors the library compiles once for every caller.
 * @author Mustafa Garip
 */

#pragma once

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/symmetric_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/channel_bias_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>

/**
 * @brief Expands ENTRY(T, AccessA, AccessB, Epilogue) for each product of a real T: the dense
 *        GEMM, the one with a channel bias and SYMM from either side.
 * @pre Expanded inside SushiBLAS::Kernels::SYCL.
 */
#define SB_PREBUILT_REAL_PRODUCTS(ENTRY, T)                                        \
    ENTRY(T, OperandAccess, OperandAccess, GemmIdentityEpilogue)                   \
    ENTRY(T, OperandAccess, OperandAccess, ChannelBiasEpilogue)                    \
    ENTRY(T, SymmetricAccess<Unconjugated>, OperandAccess, GemmIdentityEpilogue)   \
    ENTRY(T, OperandAccess, SymmetricAccess<Unconjugated>, GemmIdentityEpilogue)

/**
 * @brief Expands ENTRY(T, AccessA, AccessB, Epilogue) for each product of a complex T: the dense
 *        GEMM, SYMM and HEMM from either side.
 * @pre Expanded inside SushiBLAS::Kernels::SYCL.
 */
#define SB_PREBUILT_COMPLEX_PRODUCTS(ENTRY, T)                                     \
    ENTRY(T, OperandAccess, OperandAccess, GemmIdentityEpilogue)                   \
    ENTRY(T, SymmetricAccess<Unconjugated>, OperandAccess, GemmIdentityEpilogue)   \
    ENTRY(T, OperandAccess, SymmetricAccess<Unconjugated>, GemmIdentityEpilogue)   \
    ENTRY(T, SymmetricAccess<Conjugated>, OperandAccess, GemmIdentityEpilogue)     \
    ENTRY(T, OperandAccess, SymmetricAccess<Conjugated>, GemmIdentityEpilogue)
