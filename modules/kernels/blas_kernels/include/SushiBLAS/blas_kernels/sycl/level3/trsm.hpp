/**************************************************************************/
/* trsm.hpp                                                               */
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
 * @file trsm.hpp
 * @brief Defines the SYCL kernel of TRSM: a blocked substitution with parallel updates.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/group_tickets.hpp>

#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/blas_kernels_log_category.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/product_update.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/product_update_threshold.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/scaled_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_solve_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_system.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Returns what updates the later steps of a TRSM of T over @p vectors. */
            template<typename T>
            [[nodiscard]] constexpr TrailingUpdate trsm_update(int64_t order,
                                                               int64_t vectors) noexcept
            {
                using Block = Detail::SubstitutionBlock<T, DenseBrick, ScaledOpening<T>,
                                                        RunningSubtraction>;
                return Detail::TakesProductUpdate<Block>::value &&
                               updates_by_product(vectors, order, 1)
                           ? TrailingUpdate::Product
                           : TrailingUpdate::PerUnknown;
            }

            /**
             * @brief Solves op(A) * X = alpha * B or X * op(A) = alpha * B for X in place of B.
             * @param work `batch_size * m * n` elements under K_NEEDS_WORKSPACE, else never read.
             * @param cells Ticket cells, counter zero; swept on when they hold the solve's flags.
             * @pre When work is read, B has no padding: its last element is element m * n - 1.
             * @return The events of every launch, in order; every launch is ordered behind deps.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents trsm(sycl::queue& queue, const TriangularSolvePlan& plan,
                                           Core::Layout layout, Core::Side side, Core::Uplo uplo,
                                           Core::Transpose trans, Core::Diag diag,
                                           int64_t m, int64_t n, T alpha,
                                           const T* a, int64_t lda, int64_t str_a,
                                           T* b, int64_t ldb, int64_t str_b, int64_t batch_size,
                                           Accumulator<T>* work,
                                           const std::vector<sycl::event>& deps,
                                           const Launch::TicketCells& cells = Launch::TicketCells{})
            {
                const TriangularSystem system =
                    triangular_system(layout, side, uplo, trans, diag, m, n, lda, ldb);

                // The workspace is indexed like B, and holds m * n elements per matrix.
                SB_ASSERT(K_BLAS_KERNELS_LOG_CATEGORY, !RunningSolution<T>::K_NEEDS_WORKSPACE || m <= 0 || n <= 0 ||
                              system.unknown.index(system.order - 1, system.vectors - 1) < m * n,
                          "SYCL TRSM workspace cannot follow a padded B");

                const RightHandSide<T> rhs{b, system.unknown.row, system.unknown.col,
                                           system.vectors, str_b, batch_size, work,
                                           system.order * system.vectors};
                const TriangleOperand<T, DenseBrick> triangle{
                    DenseBrick{system.coefficient}, a, str_a, system.order, system.order,
                    system.forward};
                return Detail::substitute_triangle<PlannedSolve<IndexedSolve>, PlannedUpdate>(
                    queue, plan, triangle, system.unit_diag, rhs, ScaledOpening<T>{alpha}, deps,
                    cells);
            }

            /**
             * @brief Solves op(A) * X = alpha * B or X * op(A) = alpha * B for X, overwriting B, in
             *        the blocks the queue's device plans.
             * @param work `batch_size * m * n` elements when RunningSolution<T> needs a workspace;
             *        never read otherwise.
             * @pre When work is read, B has no padding: its last element is element m * n - 1.
             * @see kernels/README.md
             */
            template<typename T>
            [[nodiscard]] Device::SubmittedEvents trsm(sycl::queue& queue, Core::Layout layout,
                                           Core::Side side, Core::Uplo uplo, Core::Transpose trans,
                                           Core::Diag diag, int64_t m, int64_t n, T alpha,
                                           const T* a, int64_t lda, int64_t str_a,
                                           T* b, int64_t ldb, int64_t str_b, int64_t batch_size,
                                           Accumulator<T>* work,
                                           const std::vector<sycl::event>& deps,
                                           const Launch::TicketCells& cells = Launch::TicketCells{})
            {
                const bool left = (side == Core::Side::Left);
                const int64_t order = left ? m : n;
                const int64_t vectors = left ? n : m;
                const TriangularSolvePlan plan =
                    plan_triangular_solve(Device::profile_for(queue), order, batch_size * vectors,
                                          trsm_update<T>(order, vectors));

                return trsm<T>(queue, plan, layout, side, uplo, trans, diag, m, n, alpha,
                               a, lda, str_a, b, ldb, str_b, batch_size, work, deps, cells);
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
