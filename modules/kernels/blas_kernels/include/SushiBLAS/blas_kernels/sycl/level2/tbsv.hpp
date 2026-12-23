/**************************************************************************/
/* tbsv.hpp                                                               */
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
 * @file tbsv.hpp
 * @brief Defines the SYCL kernel of TBSV.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/triangular_solve.hpp>
#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Computes TBSV: solves op(A) * x = b in place for a triangular band matrix A
             *        with k off-diagonals, where x holds b on entry, in the blocks a plan gives.
             * @param lda Elements stored per column of A (column-major) or per row (row-major).
             * @param work The workspace Detail::triangular_solve states; null when none is needed.
             * @param cells Ticket cells, counter zero; swept on when they hold the solve's flags.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents tbsv(sycl::queue& queue, const TriangularSolvePlan& plan,
                                           Core::Layout layout, Core::Uplo uplo,
                                           Core::Transpose trans, Core::Diag diag,
                                           int64_t n, int64_t k, const T* a, int64_t lda, T* x,
                                           int64_t incx, Accumulator<T>* work,
                                           const std::vector<sycl::event>& deps,
                                           const Launch::TicketCells& cells = Launch::TicketCells{})
            {
                const BandAccess access = triangle_band_access(layout, uplo, trans, k, lda);
                const bool op_upper = Indexing::effective_upper(Core::is_transposed(trans),
                                                                uplo == Core::Uplo::Upper);
                const bool unit_diag = (diag == Core::Diag::Unit);
                return Detail::triangular_solve(queue, plan, access, op_upper, unit_diag, n, k, a,
                                                x, incx, work, deps, cells);
            }

            /**
             * @brief Computes TBSV as one band sweep where the device runs it and the band is no
             *        wider than the sweep's window, else as above in planned blocks.
             * @param lda Elements stored per column of A (column-major) or per row (row-major).
             * @param work The workspace Detail::triangular_solve states; null when none is needed.
             * @param cells Ticket cells, counter zero; swept on when they hold the solve's flags.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents tbsv(sycl::queue& queue, Core::Layout layout,
                                           Core::Uplo uplo, Core::Transpose trans, Core::Diag diag,
                                           int64_t n, int64_t k, const T* a, int64_t lda, T* x,
                                           int64_t incx, Accumulator<T>* work,
                                           const std::vector<sycl::event>& deps,
                                           const Launch::TicketCells& cells = Launch::TicketCells{})
            {
                const Device::Profile& profile = Device::profile_for(queue);
                const BandSweepPlan sweep =
                    plan_band_sweep(profile, n, k, 1, sizeof(Accumulator<T>));
                if (sweep.reads_one_window_back(k))
                {
                    const BandAccess access = triangle_band_access(layout, uplo, trans, k, lda);
                    const bool op_upper = Indexing::effective_upper(Core::is_transposed(trans),
                                                                    uplo == Core::Uplo::Upper);
                    return Detail::band_solve(queue, sweep, access, op_upper,
                                              diag == Core::Diag::Unit, n, k, a, x, incx, work,
                                              deps);
                }
                const TriangularSolvePlan plan = plan_vector_solve(profile, n, k);
                return tbsv<T>(queue, plan, layout, uplo, trans, diag, n, k, a, lda, x, incx, work,
                               deps, cells);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
