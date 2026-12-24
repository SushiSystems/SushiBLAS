/**************************************************************************/
/* sptrsv_sweep.hpp                                                       */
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
 * @file sptrsv_sweep.hpp
 * @brief Defines the window sweep of a triangular CSR solve and the plan that sizes it.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/prepared_divisor.hpp>
#include <SushiBLAS/arithmetic/unit_divisor.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/window_solve.hpp>

#include <SushiBLAS/sparse_kernels/triangle_index.hpp>
#include <SushiBLAS/sparse_kernels/sycl/solve_row.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the fewest rows of a sparse sweep window. */
            inline constexpr int64_t K_SPTRSV_SWEEP_BASE_ROWS = 32;

            /** @brief Holds the widest sub-group a window's present-term mask covers. */
            inline constexpr std::size_t K_SPTRSV_SWEEP_WIDEST_SUB_GROUP = 64;

            /** @brief Holds how a window sweep walks a triangular CSR solve. */
            struct SptrsvSweepPlan
            {
                int64_t rows = 0;            /**< Rows of a window; 0 when it cannot run. */
                std::size_t local_bytes = 0; /**< Local memory of the one group. */

                /** @brief Returns whether the plan runs a sweep. */
                [[nodiscard]] bool runs() const noexcept
                {
                    return rows > 0;
                }
            };

            /**
             * @brief Returns how the device of @p profile sweeps a solve of order @p n; a plan
             *        that does not run on a CPU or where the group or its local memory does not
             *        fit.
             * @param wide_bytes Bytes of the running value, Accumulator<T>.
             */
            [[nodiscard]] inline SptrsvSweepPlan plan_sptrsv_sweep(const Device::Profile& profile,
                                                                   int64_t n,
                                                                   std::size_t wide_bytes)
            {
                if (profile.is_cpu || n <= 0 ||
                    profile.sub_group_size > K_SPTRSV_SWEEP_WIDEST_SUB_GROUP)
                    return SptrsvSweepPlan{};
                const int64_t rows = std::max(K_SPTRSV_SWEEP_BASE_ROWS,
                                              static_cast<int64_t>(profile.sub_group_size));
                const std::size_t local_bytes =
                    static_cast<std::size_t>(rows * (rows + 1) + rows) * wide_bytes;
                if (rows > static_cast<int64_t>(profile.max_work_group_size) ||
                    local_bytes > profile.local_mem_bytes)
                    return SptrsvSweepPlan{};
                return SptrsvSweepPlan{rows, local_bytes};
            }

            namespace Detail
            {
                /**
                 * @brief Solves a sparse triangular system one window of rows after another in one
                 *        work-group: a row subtracts its entries of earlier windows in the order
                 *        its Rows give them and stages the window's own, then the window is solved.
                 * @tparam Rows CsrSolveRows or CscSolveRows of op(A).
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename T, typename Rows>
                class SptrsvSweepKernel
                {
                    public:
                        /** @brief Names the type a running value is carried in. */
                        using Wide = Accumulator<T>;

                        /** @brief Holds the entries an item loads before it uses any of them. */
                        static constexpr std::int32_t K_STAGE_LOADS = sizeof(Wide) > 8 ? 8 : 16;

                        /** @brief Names the local memory: the window's terms and solved values. */
                        using Local = sycl::local_accessor<Wide, 1>;

                        /** @brief Binds the solve, its window rows and the local memory. */
                        SptrsvSweepKernel(const Rows& matrix, T* b, Wide* work, bool lower,
                                          bool unit_diag, std::int32_t rows, Local local) noexcept
                            : matrix_(matrix), b_(b), work_(work), lower_(lower),
                              unit_diag_(unit_diag), rows_(rows), local_(local)
                        {

                        }

                        /** @brief Solves the system window by window. */
                        SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<1> item) const
                        {
                            const sycl::group<1> group = item.get_group();
                            const auto r = static_cast<std::int32_t>(item.get_local_id(0));
                            const RunningSolution<T> X(b_, work_, 0);
                            const int64_t n = matrix_.order();
                            SolveRow row = row_or_none(r);
                            SolveRow next = row_or_none(int64_t{rows_} + r);
                            Wide opened = right_hand_side(r);
                            Batch batch;
                            load(batch, row, 0);
                            for (int64_t w0 = 0; w0 < n; w0 += rows_)
                            {
                                const auto rb = static_cast<std::int32_t>(
                                    n - w0 < rows_ ? n - w0 : rows_);
                                // A row's offsets are asked for two windows ahead, the rest one.
                                const SolveRow after = row_or_none(w0 + 2 * int64_t{rows_} + r);
                                const Wide next_opened = right_hand_side(w0 + rows_ + r);
                                const Staged staged = gather(X, r, w0, row, batch, opened);
                                load(batch, next, 0);
                                sycl::group_barrier(group);
                                const Wide solved =
                                    unit_diag_
                                        ? solve(item, r, rb, staged, UnitDivisor<Wide>{})
                                        : solve(item, r, rb, staged,
                                                PreparedDivisor<Wide>(staged.diagonal));
                                if (r < rb)
                                    X.set(row_at(w0 + r), solved);
                                sycl::group_barrier(group);
                                row = next;
                                next = after;
                                opened = next_opened;
                            }
                        }

                    private:
                        /** @brief Holds the entries of one batch of loads. */
                        struct Batch
                        {
                            int64_t columns[K_STAGE_LOADS]; /**< The column of each entry. */
                            Wide values[K_STAGE_LOADS];     /**< The value of each entry. */
                        };

                        /** @brief Holds what a row brings to the solve of its window. */
                        struct Staged
                        {
                            Wide sum = Wide(0);      /**< b less the terms before the window. */
                            Wide diagonal = Wide(1); /**< Its diagonal; one without a row. */
                            std::uint64_t steps = 0; /**< The window's steps it has terms of. */
                        };

                        /** @brief Returns the row at position @p p, empty past the last one. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE SolveRow row_or_none(
                            int64_t p) const noexcept
                        {
                            return p < matrix_.order() ? matrix_.row(row_at(p)) : SolveRow{};
                        }

                        /** @brief Returns b at position @p p, zero past the last row. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide right_hand_side(
                            int64_t p) const noexcept
                        {
                            return p < matrix_.order() ? Wide(b_[row_at(p)]) : Wide(0);
                        }

                        /** @brief Loads the entries of @p row from entry @p first on. */
                        SUSHIBLAS_ALWAYS_INLINE void load(Batch& batch, const SolveRow& row,
                                                          int64_t first) const noexcept
                        {
                            #pragma unroll
                            for (std::int32_t u = 0; u < K_STAGE_LOADS; ++u)
                            {
                                const SolveTerm<T> term = first + u < row.count
                                                              ? matrix_.term(row, first + u)
                                                              : SolveTerm<T>{};
                                batch.columns[u] = term.column;
                                batch.values[u] = Wide(term.value);
                            }
                        }

                        /** @brief Returns the row solved at position @p p of the solve order. */
                        [[nodiscard]] int64_t row_at(int64_t p) const noexcept
                        {
                            return lower_ ? p : matrix_.order() - 1 - p;
                        }

                        /** @brief Returns the solve position of column @p j, counted from @p w0. */
                        [[nodiscard]] int64_t place_of(int64_t j, int64_t w0) const noexcept
                        {
                            return (lower_ ? j : matrix_.order() - 1 - j) - w0;
                        }

                        /** @brief Returns the solved value @p place, below zero, from window w0. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide solved_before(
                            const RunningSolution<T>& X, int64_t place, int64_t w0) const noexcept
                        {
                            // The last window's values stay in local memory until this one solves.
                            if (place >= -rows_)
                                return local_[solved_at(static_cast<std::int32_t>(place + rows_))];
                            return X.get(row_at(place + w0));
                        }

                        /**
                         * @brief Returns b, @p opened, less the row's entries before window @p w0
                         *        with its diagonal, and stages its entries in the window.
                         * @param batch The row's first entries, as load() leaves them.
                         */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Staged gather(
                            const RunningSolution<T>& X, std::int32_t r, int64_t w0,
                            const SolveRow& row, Batch& batch, Wide opened) const noexcept
                        {
                            Staged staged;
                            staged.sum = opened;
                            // A row that stores no diagonal is divided by zero, as in the serial solve.
                            if (w0 + r < matrix_.order())
                                staged.diagonal = Wide(0);
                            for (int64_t first = 0; first < row.count; first += K_STAGE_LOADS)
                            {
                                if (first > 0)
                                    load(batch, row, first);
                                // An entry past the row lies past every place the row reads.
                                int64_t places[K_STAGE_LOADS];
                                Wide solved[K_STAGE_LOADS];
                                #pragma unroll
                                for (std::int32_t u = 0; u < K_STAGE_LOADS; ++u)
                                {
                                    places[u] = first + u < row.count
                                                    ? place_of(batch.columns[u], w0)
                                                    : int64_t{rows_};
                                    solved[u] = places[u] < 0 ? solved_before(X, places[u], w0)
                                                              : Wide(0);
                                }
                                #pragma unroll
                                for (std::int32_t u = 0; u < K_STAGE_LOADS; ++u)
                                {
                                    if (places[u] < 0)
                                        RunningSubtraction{}.subtract(
                                            staged.sum, batch.values[u], solved[u]);
                                    else if (places[u] < r)
                                        stage(staged, r, static_cast<std::int32_t>(places[u]),
                                              batch.values[u]);
                                    else if (places[u] == r)
                                        staged.diagonal += batch.values[u];
                                }
                            }
                            return staged;
                        }

                        /** @brief Adds @p value to the term of window row @p r at step @p c. */
                        SUSHIBLAS_ALWAYS_INLINE void stage(Staged& staged, std::int32_t r,
                                                           std::int32_t c,
                                                           Wide value) const noexcept
                        {
                            const std::uint64_t bit = std::uint64_t{1} << c;
                            local_[at(r, c)] = (staged.steps & bit) != 0U
                                                   ? Wide(local_[at(r, c)] + value)
                                                   : value;
                            staged.steps |= bit;
                        }

                        /** @brief Returns the local offset of the term of window row r at c. */
                        [[nodiscard]] std::int32_t at(std::int32_t r, std::int32_t c) const noexcept
                        {
                            return r * (rows_ + 1) + c;
                        }

                        /** @brief Returns the local offset of the solved value of window row r. */
                        [[nodiscard]] std::int32_t solved_at(std::int32_t r) const noexcept
                        {
                            return rows_ * (rows_ + 1) + r;
                        }

                        /** @brief Solves the window of @p rb rows on the staged terms. */
                        template<typename Divisor>
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide solve(
                            sycl::nd_item<1> item, std::int32_t r, std::int32_t rb,
                            const Staged& staged, const Divisor& divisor) const
                        {
                            return solve_window(
                                item, StagedRow<Wide>{local_, at(r, 0), staged.steps},
                                solved_at(0), rb, divisor, RunningSubtraction{}, staged.sum);
                        }

                        /// @brief The rows of op(A).
                        Rows matrix_;

                        /// @brief The right-hand side in, the solution out.
                        T* b_;

                        /// @brief The running solution in Wide, when RunningSolution needs it.
                        Wide* work_;

                        /// @brief Whether op(A) is lower triangular, solved from row 0 down.
                        bool lower_;

                        /// @brief Whether the diagonal is taken as all ones.
                        bool unit_diag_;

                        /// @brief Rows of a window, a power of two.
                        std::int32_t rows_;

                        /// @brief The window's terms, then its solved values.
                        Local local_;
                };
            } // namespace Detail

            /**
             * @brief Solves op(A) x = b for a sparse triangular op(A), x replacing b, as one
             *        window sweep under @p plan.
             * @tparam Rows CsrSolveRows or CscSolveRows of op(A).
             * @param work One Accumulator<T> per element of b when
             *        RunningSolution<T>::K_NEEDS_WORKSPACE holds; never read otherwise.
             * @pre plan runs, and @p lower says whether op(A), not A, is lower triangular.
             */
            template<typename T, typename Rows>
            [[nodiscard]] sycl::event sweep_sptrsv(sycl::queue& queue, const SptrsvSweepPlan& plan,
                                                   bool lower, bool unit_diag, const Rows& matrix,
                                                   T* b, Accumulator<T>* work,
                                                   const std::vector<sycl::event>& deps)
            {
                using Kernel = Detail::SptrsvSweepKernel<T, Rows>;
                using Wide = Accumulator<T>;
                return queue.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    const Kernel kernel(matrix, b, work, lower, unit_diag,
                                        static_cast<std::int32_t>(plan.rows),
                                        typename Kernel::Local(
                                            sycl::range<1>{plan.local_bytes / sizeof(Wide)}, h));
                    const auto rows = static_cast<std::size_t>(plan.rows);
                    h.parallel_for(sycl::nd_range<1>{sycl::range<1>{rows}, sycl::range<1>{rows}},
                                   kernel);
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
