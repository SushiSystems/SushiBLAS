/**************************************************************************/
/* compile_cublas_routines.cpp                                            */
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
 * @file compile_cublas_routines.cpp
 * @brief Checks at compile time which dtype the routines of each element type stand for.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/cublas/README.md
 */

#include <cublas_routines.hpp>

#include <type_traits>

#include <cublas_v2.h>

namespace SushiBLAS::CublasReference
{
    static_assert(CublasRoutines<Half>::K_DTYPE == Core::DataType::Half);
    static_assert(CublasRoutines<float>::K_DTYPE == Core::DataType::Float32);
    static_assert(CublasRoutines<double>::K_DTYPE == Core::DataType::Float64);
    static_assert(CublasRoutines<cuFloatComplex>::K_DTYPE == Core::DataType::Complex32);
    static_assert(CublasRoutines<cuDoubleComplex>::K_DTYPE == Core::DataType::Complex64);
    static_assert(sizeof(Half) == 2, "cuBLAS reads a HALF matrix as 16-bit elements");
    static_assert(std::is_same_v<CublasRoutines<Half>::Scalar, float>,
                  "cuBLAS reads alpha and beta in the type of the sums");
} // namespace SushiBLAS::CublasReference
