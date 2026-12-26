/**************************************************************************/
/* sum_depth_slices_extern.hpp                                            */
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
 * @file sum_depth_slices_extern.hpp
 * @brief Declares the instantiations of sum_depth_slices that sushiblas compiles once.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/core/export.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/sum_depth_slices.hpp>

/** @brief Spells the instantiation of sum_depth_slices for two strided operands of T. */
#define SB_SUM_DEPTH_SLICES_OF(T)                                                    \
    sycl::event sum_depth_slices<T, OperandAccess, OperandAccess>(                   \
        sycl::queue&, const GemmDepthSlicePlan&, int64_t, int64_t, int64_t,          \
        const T*, OperandAccess, int64_t, const T*, OperandAccess, int64_t,          \
        Accumulator<T>*, int64_t, const std::vector<sycl::event>&);

/** @brief Declares the sum_depth_slices of T, so its caller compiles no body. */
#define SB_DECLARE_SUM_DEPTH_SLICES(T) \
    extern template SB_EXTERN_TEMPLATE_API SB_SUM_DEPTH_SLICES_OF(T)

/**
 * @brief Compiles the sum_depth_slices of T into the library.
 * @pre Expanded inside SushiBLAS::Kernels::SYCL::Detail.
 */
#define SB_DEFINE_SUM_DEPTH_SLICES(T) \
    template SB_API SB_SUM_DEPTH_SLICES_OF(T)

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                SB_DECLARE_SUM_DEPTH_SLICES(sycl::half)
                SB_DECLARE_SUM_DEPTH_SLICES(float)
                SB_DECLARE_SUM_DEPTH_SLICES(double)
                SB_DECLARE_SUM_DEPTH_SLICES(std::complex<float>)
                SB_DECLARE_SUM_DEPTH_SLICES(std::complex<double>)
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
