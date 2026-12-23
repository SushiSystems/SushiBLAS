/**************************************************************************/
/* lu.hpp                                                                 */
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
 * @file lu.hpp
 * @brief Defines the SYCL kernels of the batched dense LU factorisation and its solve.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/no_contraction.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

#include <SushiBLAS/linalg_kernels/lu_index.hpp>
#include <SushiBLAS/linalg_kernels/lu_panel_plan.hpp>
#include <SushiBLAS/linalg_kernels/sycl/lu_blocked.hpp>
#include <SushiBLAS/linalg_kernels/sycl/lu_substitute.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the widest work-group one matrix of lu_factor is given. */
            constexpr std::size_t K_LU_GROUP = 128;

            /**
             * @brief Factors each of @p batch matrices a rank-one step at a time, one work-group
             *        a matrix, in global memory.
             * @pre @p batch is above zero.
             * @see modules/kernels/linalg_kernels/README.md
             */
            template<typename T>
            sycl::event lu_factor_rank_one(sycl::queue& q, T* matrices, std::uint32_t* pivots,
                                           std::uint32_t* singular, std::size_t n,
                                           std::size_t batch, const std::vector<sycl::event>& deps)
            {

                // The fold of max|a| needs a power of two; the result depends on no group width.
                const std::size_t group =
                    Reduce::floor_pow2(Launch::bounded_group_size(q, K_LU_GROUP));

                return q.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    sycl::local_accessor<T, 1> tile(sycl::range<1>(group), h);
                    sycl::local_accessor<std::size_t, 1> pivot_row(sycl::range<1>(1), h);
                    sycl::local_accessor<int, 1> failed(sycl::range<1>(1), h);
                    Launch::per_group(h, batch, group,
                        [=](std::size_t b, const sycl::nd_item<1>& it)
                        {
                            SB_FP_CONTRACT_OFF
                            const sycl::group<1> g = it.get_group();
                            const std::size_t lid = it.get_local_id(0);
                            T* a = matrices + b * n * n;
                            std::uint32_t* p = pivots + b * n;

                            // Only local item 0 reads largest: it alone searches the pivots.
                            T largest = T(0);
                            Reduce::group_fold<Reduce::NaNIgnoringMax, T>(
                                it, group, tile, Reduce::LaneWalk{lid, n * n, group},
                                [&](std::size_t e) -> T { return sycl::fabs(a[e]); },
                                [&](T folded) { largest = sycl::fmax(T(0), folded); });
                            const T threshold = Indexing::lu_threshold(n, largest);

                            for (std::size_t k = 0; k < n; ++k)
                            {
                                if (lid == 0)
                                {
                                    const Indexing::LuPivot<T> best =
                                        Indexing::lu_pivot_search(a, n, k);
                                    pivot_row[0] = best.row;
                                    failed[0] = Indexing::lu_pivot_usable(best.magnitude, threshold) ? 0 : 1;
                                }
                                sycl::group_barrier(g);

                                if (failed[0] != 0)
                                {
                                    for (std::size_t i = k + lid; i < n; i += group)
                                        p[i] = static_cast<std::uint32_t>(i);
                                    if (lid == 0)
                                        singular[b] = 1U;
                                    return;
                                }

                                const std::size_t row = pivot_row[0];
                                if (lid == 0)
                                    p[k] = static_cast<std::uint32_t>(row);
                                if (row != k)
                                    for (std::size_t j = lid; j < n; j += group)
                                    {
                                        const T held = a[k * n + j];
                                        a[k * n + j] = a[row * n + j];
                                        a[row * n + j] = held;
                                    }
                                sycl::group_barrier(g);

                                const T inverse = T(1) / a[k * n + k];
                                for (std::size_t i = k + 1 + lid; i < n; i += group)
                                    a[i * n + k] *= inverse;
                                sycl::group_barrier(g);

                                const std::size_t width = n - k - 1;
                                for (std::size_t e = lid; e < width * width; e += group)
                                {
                                    const Indexing::LuCell cell = Indexing::lu_trailing_cell(k, width, e);
                                    const T product = a[cell.row * n + k] * a[k * n + cell.column];
                                    a[cell.row * n + cell.column] -= product;
                                }
                                sycl::group_barrier(g);
                            }
                            if (lid == 0)
                                singular[b] = 0U;
                        });
                });
            }

            /**
             * @brief Factors P A = L U with partial pivoting for each of @p batch matrices.
             * @note One work-group per matrix, blocked where a panel fits local memory; every
             *       element takes its updates in ascending step order, so the result does not
             *       depend on the group's width or the panel's.
             * @see modules/kernels/linalg_kernels/README.md
             */
            template<typename T>
            sycl::event lu_factor(sycl::queue& q, T* matrices, std::uint32_t* pivots,
                                  std::uint32_t* singular, std::size_t n, std::size_t batch,
                                  const std::vector<sycl::event>& deps)
            {
                if (batch == 0)
                    return q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        h.single_task([] {});
                    });
                const std::size_t group = Reduce::floor_pow2(
                    Launch::bounded_group_size(q, Indexing::K_LU_BLOCKED_GROUP));
                const std::size_t width = Indexing::lu_panel_width(
                    n, group, sizeof(T), Device::profile_for(q).local_mem_bytes);
                if (width > 0)
                    return lu_factor_blocked<T>(q, matrices, pivots, singular, n, batch, width,
                                                group, deps);
                return lu_factor_rank_one<T>(q, matrices, pivots, singular, n, batch, deps);
            }

            /**
             * @brief Solves A X = B for each of @p batch matrices lu_factor factored, in place.
             * @note One work-item per right-hand side column, in the reference's order.
             * @pre No matrix of the batch was reported singular.
             * @see modules/kernels/linalg_kernels/README.md
             */
            template<typename T>
            sycl::event lu_solve(sycl::queue& q, const T* factors, const std::uint32_t* pivots,
                                 T* rhs, std::size_t n, std::size_t rhs_count, std::size_t batch,
                                 const std::vector<sycl::event>& deps)
            {
                const std::size_t count = batch * rhs_count;
                if (count == 0 || n == 0)
                    return q.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        h.single_task([] {});
                    });

                return q.submit([&](sycl::handler& h)
                {
                    h.depends_on(deps);
                    Launch::indexed(h, q, count, [=](std::size_t flat)
                    {
                        const Indexing::LuSolveCell cell = Indexing::lu_solve_cell(flat, rhs_count);
                        const std::size_t b = cell.matrix;
                        lu_substitute<LuDiagonal::MultiplyByReciprocal>(
                            factors + b * n * n, pivots + b * n,
                            rhs + b * n * rhs_count + cell.column, n, rhs_count);
                    });
                });
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
