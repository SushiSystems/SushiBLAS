/**************************************************************************/
/* indexed_solve.hpp                                                      */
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
 * @file indexed_solve.hpp
 * @brief Defines IndexedSolve, the launch policy that solves a block as a work-item per stream.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/launch_1d.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/substitution_solve.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Launches a block's solve as one work-item per stream, in the shape the
             *        queue's device plans.
             * @see kernels/README.md
             */
            struct IndexedSolve
            {
                /** @brief Submits the serial solve of block for every stream in [0, streams). */
                template<typename Block>
                static void launch(sycl::handler& h, const sycl::queue& queue, std::size_t streams,
                                   const Block& block)
                {
                    Launch::indexed(h, queue, streams, Detail::SubstitutionSolve<Block>{block});
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
