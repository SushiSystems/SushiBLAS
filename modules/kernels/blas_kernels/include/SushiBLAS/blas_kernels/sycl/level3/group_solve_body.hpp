/**************************************************************************/
/* group_solve_body.hpp                                                   */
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
 * @file group_solve_body.hpp
 * @brief Defines GroupSolveBody, the work-group solve of one diagonal block, and group_solve_body, which builds it.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/solve_local_memory.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves one diagonal block for one stream in a work-group: the work-item
                 *        of a step solves it, then every later step subtracts it, reading its
                 *        coefficients from panels of the triangle staged in local memory.
                 * @tparam Block A SubstitutionBlock.
                 * @pre The work-group holds one work-item per step of the block.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct GroupSolveBody
                {
                    using T = typename Block::Element; /**< The element type. */
                    using W = typename Block::Wide;    /**< The type a running value is carried in. */

                    Block block;                       /**< The block solved. */
                    sycl::local_accessor<W, 1> solved; /**< One solved value per step. */
                    sycl::local_accessor<T, 1> panel;  /**< One row of columns + 1 per step. */
                    int64_t columns = 1;               /**< Columns of one staged panel. */

                    /** @brief Solves the step the work-item owns for one stream. */
                    void solve(sycl::nd_item<1> item, const Indexing::StreamId& stream) const
                    {
                        const int64_t v = stream.vector;
                        const T* A = block.triangle.matrix(stream.batch);
                        const T* B = block.rhs.entry(stream.batch);
                        const RunningSolution<T> X = block.rhs.solution(stream.batch);

                        const int64_t width = block.last - block.first;
                        const int64_t lane = static_cast<int64_t>(item.get_local_id(0));
                        const int64_t s = block.step(lane);
                        const int64_t target = block.rhs.index(s, v);
                        const int64_t row = lane * (columns + 1);
                        const W pivot = block.diagonal(A, s);
                        W sum = block.opening.running(B, X, target, block.opens);

                        // Step j is subtracted from a later step in the order the serial solve takes.
                        for (int64_t j = 0; j < width; ++j)
                        {
                            const int64_t slot = j % columns;
                            if (slot == 0)
                            {
                                sycl::group_barrier(item.get_group());
                                stage(A, lane, j);
                            }
                            if (j == lane)
                            {
                                const W value = block.solved_by(sum, pivot);
                                X.set(target, value);
                                solved[static_cast<std::size_t>(j)] = value;
                            }
                            sycl::group_barrier(item.get_group());

                            if (j < lane && block.reads(s, block.step(j)))
                                block.update.subtract(
                                    sum, W(panel[static_cast<std::size_t>(row + slot)]),
                                    W(solved[static_cast<std::size_t>(j)]));
                        }
                    }

                    private:
                        /**
                         * @brief Stages the coefficients of steps [j0, j0 + columns) every step
                         *        subtracts, the work-items walking the stored axis.
                         */
                        void stage(const T* A, int64_t lane, int64_t j0) const noexcept
                        {
                            const int64_t width = block.last - block.first;
                            const int64_t count = width * columns;
                            const bool down_columns = block.triangle.brick.contiguous_columns();
                            for (int64_t i = lane; i < count; i += width)
                            {
                                const int64_t r = down_columns ? i % width : i / columns;
                                const int64_t c = down_columns ? i / width : i % columns;
                                const int64_t j = j0 + c;
                                const int64_t s = block.step(r);
                                const int64_t t = block.step(j);
                                const bool needed = j < width && j < r && block.reads(s, t);
                                panel[static_cast<std::size_t>(r * (columns + 1) + c)] =
                                    needed ? block.triangle.brick.at(A, s, t) : T(0);
                            }
                        }
                };

                /**
                 * @brief Returns the group solve of block with the local arrays group_solve_local
                 *        names for the columns the queue's device fits.
                 * @pre group_panel_columns gives at least one column for the block.
                 */
                template<typename Block>
                [[nodiscard]] GroupSolveBody<Block> group_solve_body(sycl::handler& h,
                                                                     const sycl::queue& queue,
                                                                     const Block& block)
                {
                    using T = typename Block::Element;
                    using W = typename Block::Wide;
                    const int64_t width = block.last - block.first;
                    const int64_t columns = group_panel_columns(Device::profile_for(queue), width,
                                                                sizeof(W), sizeof(T));
                    const GroupSolveLocal local = group_solve_local(width, columns);
                    return GroupSolveBody<Block>{
                        block, sycl::local_accessor<W, 1>(sycl::range<1>(local.solved), h),
                        sycl::local_accessor<T, 1>(sycl::range<1>(local.panel), h), columns};
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
