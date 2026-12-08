/**************************************************************************/
/* substitution_solve.hpp                                                 */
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
 * @file substitution_solve.hpp
 * @brief Defines SubstitutionSolve, the serial solve of one diagonal block per stream.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Solves the steps of one diagonal block for one right-hand-side vector.
                 * @tparam Block A SubstitutionBlock.
                 * @see kernels/README.md
                 */
                template<typename Block>
                struct SubstitutionSolve
                {
                    Block block; /**< The block solved. */

                    /** @brief Solves the block for the vector and the batch entry index names. */
                    void operator()(std::size_t index) const
                    {
                        using T = typename Block::Element;
                        const Indexing::StreamId stream =
                            Indexing::split_stream(static_cast<int64_t>(index), block.rhs.vectors);
                        const int64_t v = stream.vector;
                        const T* A = block.triangle.matrix(stream.batch);
                        const T* B = block.rhs.entry(stream.batch);
                        const RunningSolution<T> X = block.rhs.solution(stream.batch);

                        if (block.triangle.forward)
                        {
                            for (int64_t s = block.first; s < block.last; ++s)
                            {
                                const int64_t target = block.rhs.index(s, v);
                                const Accumulator<T> sum = block.less_ascending(
                                    A, X, block.opening.running(B, X, target, block.opens), s, v,
                                    block.first_in_block(s), s);
                                X.set(target, block.solved(A, sum, s));
                            }
                        }
                        else
                        {
                            for (int64_t s = block.last - 1; s >= block.first; --s)
                            {
                                const int64_t target = block.rhs.index(s, v);
                                const Accumulator<T> sum = block.less_descending(
                                    A, X, block.opening.running(B, X, target, block.opens), s, v,
                                    s + 1, block.end_in_block(s));
                                X.set(target, block.solved(A, sum, s));
                            }
                        }
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
