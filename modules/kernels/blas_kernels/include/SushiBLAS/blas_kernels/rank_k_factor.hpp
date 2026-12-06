/**************************************************************************/
/* rank_k_factor.hpp                                                      */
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
 * @file rank_k_factor.hpp
 * @brief Declares second_factor, the access of the transposed factor of a rank-k or rank-2k update.
 * @author Mustafa Garip
 */

#pragma once

#include <type_traits>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns the access of Conj(op(Y))^T from the access of op(Y): transposed, and
         *        conjugated once more under Conjugated.
         * @tparam Conj Unconjugated for SYRK and SYR2K, Conjugated for HERK and HER2K.
         * @see modules/kernels/blas_kernels/README.md
         */
        template<typename Conj>
        [[nodiscard]] inline OperandAccess second_factor(const OperandAccess& rows) noexcept
        {
            OperandAccess second = rows.transposed();
            second.conjugated = (rows.conjugated != std::is_same_v<Conj, Conjugated>);
            return second;
        }
    } // namespace Kernels
} // namespace SushiBLAS
