/**************************************************************************/
/* gemm_tile_dtype.hpp                                                    */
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
 * @file gemm_tile_dtype.hpp
 * @brief Declares gemm_tile_dtype, the DataType of an element type of the GEMM kernels.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns the DataType of an element type the GEMM kernels are compiled for.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] inline constexpr Core::DataType gemm_tile_dtype() noexcept
        {
            if constexpr (std::is_same<T, sycl::half>::value)
                return Core::DataType::Half;
            else if constexpr (std::is_same<T, double>::value)
                return Core::DataType::Float64;
            else if constexpr (std::is_same<T, std::complex<float>>::value)
                return Core::DataType::Complex32;
            else if constexpr (std::is_same<T, std::complex<double>>::value)
                return Core::DataType::Complex64;
            else
                return Core::DataType::Float32;
        }
    } // namespace Kernels
} // namespace SushiBLAS
