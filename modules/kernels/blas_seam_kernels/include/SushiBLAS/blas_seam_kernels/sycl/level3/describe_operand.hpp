/**************************************************************************/
/* describe_operand.hpp                                                   */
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
 * @file describe_operand.hpp
 * @brief Declares describe_operand, what the product chooser reads of one operand.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/describe_operand_strides.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Returns what the chooser reads of one operand of T.
             * @param stride_batch Elements between the operands of two batch entries.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename Access>
            [[nodiscard]] OperandTraits describe_operand(const T* p, const Access& access,
                                                         int64_t stride_batch) noexcept
            {
                OperandTraits traits = describe_operand_strides(access, stride_batch);
                traits.matrix_fragments = false;
                if constexpr (std::is_same<T, sycl::half>::value &&
                              GemmOperandTraits<Access>::K_MATRIX_FRAGMENTS)
                    traits.matrix_fragments = Detail::joint_matrix_operand(p, access, stride_batch);
                static_cast<void>(p);
                return traits;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
