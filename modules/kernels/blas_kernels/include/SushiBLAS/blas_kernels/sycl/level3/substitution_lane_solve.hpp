/**************************************************************************/
/* substitution_lane_solve.hpp                                            */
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
 * @file substitution_lane_solve.hpp
 * @brief Defines SubstitutionLaneSolve, the kernel that solves a work-item per vector from staged rows.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves one diagonal block for a group of right-hand-side vectors of one
                 *        batch entry in a work-group, a work-item per vector, reading the triangle
                 *        from panels of rows staged in local memory.
                 * @tparam Block A SubstitutionBlock.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct SubstitutionLaneSolve
                {
                    using T = typename Block::Element; /**< The element type. */
                    using W = typename Block::Wide;    /**< The type a running value is carried in. */

                    Block block;                      /**< The block solved. */
                    sycl::local_accessor<T, 1> panel; /**< Rows of width coefficients. */
                    int64_t rows = 1;                 /**< Rows of one staged panel. */
                    int64_t groups_per_entry = 1;     /**< Work-groups that cover one entry's vectors. */

                    /** @brief Solves the block for the vector the work-item names, if any. */
                    void operator()(sycl::nd_item<1> item) const
                    {
                        const int64_t group = static_cast<int64_t>(item.get_group(0));
                        const int64_t lanes = static_cast<int64_t>(item.get_local_range(0));
                        const int64_t lane = static_cast<int64_t>(item.get_local_id(0));
                        const int64_t batch = group / groups_per_entry;
                        const int64_t v = (group % groups_per_entry) * lanes + lane;
                        const T* A = block.triangle.matrix(batch);
                        const int64_t width = block.last - block.first;

                        for (int64_t p0 = 0; p0 < width; p0 += rows)
                        {
                            sycl::group_barrier(item.get_group());
                            stage(A, lane, lanes, p0);
                            sycl::group_barrier(item.get_group());

                            const int64_t end = (p0 + rows < width) ? p0 + rows : width;
                            if (v < block.rhs.vectors)
                                for (int64_t p = p0; p < end; ++p)
                                    solve_step(batch, v, p, (p - p0) * width);
                        }
                    }

                    private:
                        /** @brief Solves the step at position p for vector v from its staged row. */
                        void solve_step(int64_t batch, int64_t v, int64_t p,
                                        int64_t row) const noexcept
                        {
                            const T* B = block.rhs.entry(batch);
                            const RunningSolution<T> X = block.rhs.solution(batch);
                            const int64_t s = block.step(p);
                            const int64_t target = block.rhs.index(s, v);
                            const int64_t first = block.first;
                            W sum = block.opening.running(B, X, target, block.opens);

                            if (block.triangle.forward)
                            {
                                for (int64_t t = block.first_in_block(s); t < s; ++t)
                                    block.update.subtract(
                                        sum, W(panel[static_cast<std::size_t>(row + t - first)]),
                                        X.get(block.rhs.index(t, v)));
                            }
                            else
                            {
                                for (int64_t t = block.end_in_block(s) - 1; t > s; --t)
                                    block.update.subtract(
                                        sum, W(panel[static_cast<std::size_t>(row + t - first)]),
                                        X.get(block.rhs.index(t, v)));
                            }
                            X.set(target, block.solved_by(
                                              sum, W(panel[static_cast<std::size_t>(row + s - first)])));
                        }

                        /**
                         * @brief Stages the coefficients the steps at positions [p0, p0 + rows)
                         *        read, the work-items walking the stored axis.
                         */
                        void stage(const T* A, int64_t lane, int64_t lanes,
                                   int64_t p0) const noexcept
                        {
                            const int64_t width = block.last - block.first;
                            const int64_t count = rows * width;
                            const bool down_columns = block.triangle.brick.contiguous_columns();
                            for (int64_t i = lane; i < count; i += lanes)
                            {
                                const int64_t r = down_columns ? i % rows : i / width;
                                const int64_t c = down_columns ? i / rows : i % width;
                                const int64_t p = p0 + r;
                                const int64_t s = block.step(p);
                                const int64_t t = block.first + c;
                                const bool needed = p < width && block.reads(s, t);
                                panel[static_cast<std::size_t>(r * width + c)] =
                                    needed ? block.triangle.brick.at(A, s, t) : T(0);
                            }
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
