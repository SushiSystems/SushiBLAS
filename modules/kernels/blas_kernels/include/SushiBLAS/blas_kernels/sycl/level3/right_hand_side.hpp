/**************************************************************************/
/* right_hand_side.hpp                                                    */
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
 * @file right_hand_side.hpp
 * @brief Defines RightHandSide, the right-hand side of a substitution and its wide workspace.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Holds the right-hand side as steps x vectors with strides, per batch entry,
             *        and the wide workspace addressed like it.
             * @see kernels/README.md
             */
            template<typename T>
            struct RightHandSide
            {
                T* data = nullptr;                  /**< The first right-hand side of the batch. */
                int64_t step_stride = 1;            /**< Elements from step s to step s + 1. */
                int64_t vector_stride = 0;          /**< Elements from vector v to vector v + 1. */
                int64_t vectors = 1;                /**< Independent substitutions per entry. */
                int64_t batch_stride = 0;           /**< Elements from one entry to the next. */
                int64_t batches = 1;                /**< Entries of the batch. */
                Accumulator<T>* work = nullptr;     /**< The wide solution, or null. */
                int64_t work_stride = 0;            /**< Workspace elements per entry. */

                /** @brief Returns the offset of unknown (s, v) within one entry. */
                [[nodiscard]] constexpr int64_t index(int64_t s, int64_t v) const noexcept
                {
                    return s * step_stride + v * vector_stride;
                }

                /** @brief Returns the right-hand side of one batch entry. */
                [[nodiscard]] T* entry(int64_t batch_id) const noexcept
                {
                    return data + batch_id * batch_stride;
                }

                /** @brief Returns the running solution of one batch entry. */
                [[nodiscard]] RunningSolution<T> solution(int64_t batch_id) const noexcept
                {
                    return RunningSolution<T>(entry(batch_id), work, batch_id * work_stride);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
