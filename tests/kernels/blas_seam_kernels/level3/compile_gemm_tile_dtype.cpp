/**************************************************************************/
/* compile_gemm_tile_dtype.cpp                                            */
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
 * @file compile_gemm_tile_dtype.cpp
 * @brief Checks at compile time the DataType of the five element types of the GEMM kernels; the
 *        build compiles it and no test runner lists it.
 * @author Mustafa Garip
 */

#include <complex>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_dtype.hpp>

namespace SushiBLAS
{
    using Core::DataType;
    using Kernels::gemm_tile_dtype;

    static_assert(gemm_tile_dtype<sycl::half>() == DataType::Half, "HALF is sycl::half");
    static_assert(gemm_tile_dtype<float>() == DataType::Float32, "FLOAT32 is float");
    static_assert(gemm_tile_dtype<double>() == DataType::Float64, "FLOAT64 is double");
    static_assert(gemm_tile_dtype<std::complex<float>>() == DataType::Complex32,
                  "COMPLEX32 is a pair of floats");
    static_assert(gemm_tile_dtype<std::complex<double>>() == DataType::Complex64,
                  "COMPLEX64 is a pair of doubles");
} // namespace SushiBLAS
