/**************************************************************************/
/* compile_triangular_plan.cpp                                            */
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
 * @file compile_triangular_plan.cpp
 * @brief Checks at compile time that triangular_plan.hpp gathers the plan, local memory, launch and product headers; no test runner lists it.
 * @author Mustafa Garip
 */

#include <SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp>

namespace SushiBLAS
{
    static_assert(Kernels::SYCL::TriangularSolvePlan{4}.block_width(10) == 4,
                  "the gatherer reaches triangular_solve_plan.hpp");
    static_assert(Kernels::SYCL::group_solve_local_bytes(1, 1, 8, 8) > 0,
                  "the gatherer reaches solve_local_memory.hpp");
    static_assert(sizeof(Kernels::SYCL::SolveLaunch) == 1, "the gatherer reaches solve_launch.hpp");
    static_assert(Kernels::SYCL::updates_by_product(Kernels::SYCL::K_PRODUCT_UPDATE_VECTORS, 1, 1),
                  "the gatherer reaches product_update_threshold.hpp");
} // namespace SushiBLAS
