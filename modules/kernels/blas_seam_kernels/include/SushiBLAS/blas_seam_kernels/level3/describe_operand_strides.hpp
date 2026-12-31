/**************************************************************************/
/* describe_operand_strides.hpp                                           */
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
 * @file describe_operand_strides.hpp
 * @brief Declares describe_operand_strides, what the product chooser reads of an operand whose address is not bound yet.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns what the chooser reads of one operand from its strides alone, taking its
         *        start as aligned to 16 bytes; a launch checks the bound address again.
         * @param stride_batch Elements between the operands of two batch entries.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename Access>
        [[nodiscard]] constexpr OperandTraits describe_operand_strides(const Access& access,
                                                                       int64_t stride_batch) noexcept
        {
            using Traits = GemmOperandTraits<Access>;
            OperandTraits traits;
            traits.rows_contiguous = Traits::rows_contiguous(access);
            traits.vector_fetch = Traits::K_RUNS != OperandRuns::None;
            traits.lead = Traits::lead(access);
            traits.matrix_fragments = Traits::K_MATRIX_FRAGMENTS &&
                                      matrix_fragment_strides_fit(traits.lead, stride_batch);
            return traits;
        }
    } // namespace Kernels
} // namespace SushiBLAS
