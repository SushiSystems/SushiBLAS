/**************************************************************************/
/* substitution_system.hpp                                                */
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
 * @file substitution_system.hpp
 * @brief Declares SubstitutionSystem, a lower triangle and a right-hand side, solved serially.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Holds a dense lower FLOAT32 triangle, row by row, and its right-hand side. */
        struct SubstitutionSystem
        {
            std::int32_t order = 0;   /**< Rows of the triangle. */
            std::vector<float> a;     /**< Element (r, c) at r * order + c. */
            std::vector<float> b;     /**< The right-hand side. */

            /** @brief Builds a system of fractions, its right-hand side times @p scale. */
            SubstitutionSystem(std::int32_t rows, float scale)
                : order(rows), a(small_integers<float>(static_cast<std::size_t>(rows * rows), 11)),
                  b(small_integers<float>(static_cast<std::size_t>(rows), 13))
            {
                for (float& value : a)
                    value = value * 0.0037F + 0.0011F;
                for (std::int32_t r = 0; r < rows; ++r)
                    a[static_cast<std::size_t>(r * rows + r)] = 7.3F + static_cast<float>(r % 5);
                for (float& value : b)
                    value *= scale;
            }

            /**
             * @brief Returns the solution of the first @p rows rows by one work-item of
             *        @p queue, each product fused into the running value.
             * @param unit Whether the diagonal is taken as one.
             */
            [[nodiscard]] std::vector<float> serial_solution(sycl::queue& queue, std::int32_t rows,
                                                             bool unit) const
            {
                const SharedArray<float> matrix(queue, a);
                SharedArray<float> solution(queue, {b.begin(), b.begin() + rows});
                const float* const A = matrix.get();
                float* const x = solution.get();
                const std::int32_t n = order;
                queue.single_task([=]
                {
                    for (std::int32_t r = 0; r < rows; ++r)
                    {
                        float sum = x[r];
                        for (std::int32_t c = 0; c < r; ++c)
                            sum = sycl::fma(-A[r * n + c], x[c], sum);
                        x[r] = unit ? sum : sum / A[r * n + r];
                    }
                }).wait_and_throw();
                return solution.values();
            }
        };
    } // namespace Test
} // namespace SushiBLAS
