/**************************************************************************/
/* single_task_solve.hpp                                                  */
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
 * @file single_task_solve.hpp
 * @brief Defines SingleTaskSolve, the launch policy that solves a one-stream block as a single task.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/substitution_solve.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a block's solve of the one stream as a single task.
             * @see kernels/README.md
             */
            struct SingleTaskSolve
            {
                /**
                 * @brief Submits the serial solve of block for stream 0 as a single task.
                 * @pre streams is one.
                 */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue&, std::size_t,
                                   const Block& block)
                {
                    const Detail::SubstitutionSolve<Block> solve{block};
                    h.single_task([=]() { solve(std::size_t{0}); });
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
