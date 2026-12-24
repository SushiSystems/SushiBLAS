/**************************************************************************/
/* sptrsv.hpp                                                             */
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
 * @file sptrsv.hpp
 * @brief Defines the SYCL kernel of the sparse triangular solve.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>

#include <SushiBLAS/sparse_kernels/sparse_kernels_log_category.hpp>
#include <SushiBLAS/sparse_kernels/csr_pattern.hpp>
#include <SushiBLAS/sparse_kernels/triangle_index.hpp>
#include <SushiBLAS/sparse_kernels/sycl/csr_solve_rows.hpp>
#include <SushiBLAS/sparse_kernels/sycl/sptrsv_sweep.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Solves op(A) * x = b for a triangular CSR A, x replacing b: a GPU sweeps the
             *        untransposed solve a window of rows at a time; the rest runs in one item.
             * @param uplo The triangle of A that is read; entries of the other one are skipped.
             * @param work One Accumulator<T> per element of b when
             *        RunningSolution<T>::K_NEEDS_WORKSPACE holds; never read otherwise.
             * @see kernels/README.md
             */
            template<typename T, typename Index>
            [[nodiscard]] sycl::event sptrsv(sycl::queue& queue, Core::Uplo uplo,
                                             Core::Transpose trans, Core::Diag diag,
                                             CsrPattern<Index> pattern, const T* values, T* b,
                                             Accumulator<T>* work,
                                             const std::vector<sycl::event>& deps)
            {
                using W = Accumulator<T>;

                const int64_t n = pattern.rows;
                const bool lower = (uplo == Core::Uplo::Lower);
                const bool unit_diag = (diag == Core::Diag::Unit);
                const bool transposed = Core::is_transposed(trans);
                const bool conjugated = Core::is_conjugated(trans);

                const Device::Profile& profile = Device::profile_for(queue);
                const SptrsvSweepPlan sweep = plan_sptrsv_sweep(profile, n, sizeof(W));
                if (!transposed && n > 1 && sweep.runs())
                    return sweep_sptrsv<T>(queue, sweep, lower, unit_diag,
                                           CsrSolveRows<T, Index>{pattern, values}, b, work, deps);

                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    h.single_task([=]()
                    {
                        const RunningSolution<T> X(b, work, 0);
                        const RunningSubtraction update{};

                        if (!transposed)
                        {
                            // A lower triangle is solved from row 0 down, an upper one upwards.
                            for (int64_t step = 0; step < n; ++step)
                            {
                                const int64_t i = Indexing::ordered_row(step, n, lower);

                                W sum = W(b[i]);
                                W diagonal(0);
                                for (int64_t k = pattern.row_begin(i); k < pattern.row_end(i); ++k)
                                {
                                    const int64_t j = pattern.column(k);
                                    if (j == i)
                                        diagonal += W(values[k]);
                                    else if (Indexing::in_stored_triangle(lower, j, i))
                                        update.subtract(sum, W(values[k]), X.get(j));
                                }
                                X.set(i, unit_diag ? sum : divide(sum, diagonal));
                            }
                            return;
                        }

                        for (int64_t j = 0; j < n; ++j)
                            X.set(j, W(b[j]));

                        // op(A) of a lower triangle is upper, so its rows are solved from n - 1 up.
                        for (int64_t step = 0; step < n; ++step)
                        {
                            const int64_t i = Indexing::ordered_row(step, n, !lower);

                            W diagonal(0);
                            for (int64_t k = pattern.row_begin(i); k < pattern.row_end(i); ++k)
                            {
                                if (pattern.column(k) == i)
                                    diagonal += W(conjugate_if(conjugated, values[k]));
                            }

                            const W solved = unit_diag ? X.get(i) : divide(X.get(i), diagonal);
                            X.set(i, solved);

                            for (int64_t k = pattern.row_begin(i); k < pattern.row_end(i); ++k)
                            {
                                const int64_t j = pattern.column(k);
                                if (!Indexing::in_stored_triangle(lower, j, i))
                                    continue;
                                W sum = X.get(j);
                                update.subtract(sum, W(conjugate_if(conjugated, values[k])),
                                                solved);
                                X.set(j, sum);
                            }
                        }
                    });
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
