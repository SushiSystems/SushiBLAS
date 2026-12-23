/**************************************************************************/
/* substitution_open.hpp                                                  */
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
 * @file substitution_open.hpp
 * @brief Defines SubstitutionOpen, the kernel that copies the right-hand side into the running solution.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Copies every element of the right-hand side into the running solution.
                 * @see kernels/README.md
                 */
                template<typename T>
                struct SubstitutionOpen
                {
                    RightHandSide<T> rhs; /**< The right-hand side and its workspace. */
                    int64_t order = 0;    /**< Steps of one substitution. */

                    /** @brief Opens the unknown that index names. */
                    void operator()(std::size_t index) const
                    {
                        const Indexing::UpdateUnknown unknown = Indexing::update_unknown(
                            static_cast<int64_t>(index), Indexing::TrailingRange{0, order},
                            rhs.vectors, rhs.step_stride == 1);
                        const int64_t at = rhs.index(unknown.step, unknown.vector);
                        const T* B = rhs.entry(unknown.batch);
                        rhs.solution(unknown.batch).set(at, Accumulator<T>(B[at]));
                    }
                };

                /**
                 * @brief Submits SubstitutionOpen over every unknown of @p rhs behind @p deps.
                 * @see kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] sycl::event submit_open(sycl::queue& queue,
                                                      const RightHandSide<T>& rhs, int64_t order,
                                                      const std::vector<sycl::event>& deps)
                {
                    const SubstitutionOpen<T> open{rhs, order};
                    const std::size_t unknowns =
                        static_cast<std::size_t>(rhs.batches * rhs.vectors * order);
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        Launch::indexed(h, queue, unknowns, open);
                    });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
