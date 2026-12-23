/**************************************************************************/
/* sptrsv_by_columns.hpp                                                  */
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
 * @file sptrsv_by_columns.hpp
 * @brief Declares sptrsv_by_columns, the transposed sparse solve swept over a column view.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>

#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_solve_rows.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csc_view.hpp>
#include <SushiBLAS/sparse_kernels/sycl/sptrsv_sweep.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Solves op(A) * x = b for a triangular CSR A and a transposing op, x replacing
             *        b: lays A out by columns in @p scratch and sweeps them under @p sweep.
             * @param work One Accumulator<T> per element of b where RunningSolution<T> needs it.
             * @param scratch layout.bytes device bytes, 16-byte aligned.
             * @pre sweep runs, trans transposes, and layout is csc_view_layout of A, not empty.
             * @see modules/kernels/sparse_kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] Device::SubmittedEvents sptrsv_by_columns(
                sycl::queue& queue, const SptrsvSweepPlan& sweep, Core::Uplo uplo,
                Core::Transpose trans, Core::Diag diag, CsrPattern<Index> pattern, const T* values,
                T* b, Accumulator<T>* work, void* scratch, const CscViewLayout& layout,
                const std::vector<sycl::event>& deps)
            {
                // The transpose of an upper triangle is lower, so it is solved from row 0 down.
                const bool lower = uplo == Core::Uplo::Upper;
                Device::SubmittedEvents submitted;
                const CscView<T> view = build_csc_view<T, Index>(queue, pattern, values, scratch,
                                                                 layout, deps, submitted);
                const CscSolveRows<T> matrix{view, Core::is_conjugated(trans), !lower};
                submitted.append(sweep_sptrsv<T>(queue, sweep, lower, diag == Core::Diag::Unit,
                                                 matrix, b, work, {submitted.events().back()}));
                return submitted;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
