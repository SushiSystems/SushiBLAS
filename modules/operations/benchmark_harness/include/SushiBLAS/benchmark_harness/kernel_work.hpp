/**************************************************************************/
/* kernel_work.hpp                                                        */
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
 * @file kernel_work.hpp
 * @brief States the work of a row whose body launches a kernel itself
 * @author Mustafa Garip
 * @see modules/operations/benchmark_harness/README.md
 */

#pragma once

#include <cstring>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>
#include <SushiBLAS/cost/cost_table.hpp>
#include <SushiBLAS/benchmark_harness/result_row.hpp>

namespace SushiBLAS
{
    namespace Bench
    {
        /**
         * @brief States in work one launch of a kernel of operation over shape.
         *
         * No node of a graph states the cost of such a launch, so its row would carry none.
         * @param operation A name the cost table holds, such as "blas.lvl3.gemm".
         */
        inline void state_kernel_work(RowWork& work, const char* operation, const CostShape& shape,
                                      double read_bytes, double written_bytes)
        {
            const SushiRuntime::OperationID id(
                SushiRuntime::OperationID::hash(operation, std::strlen(operation)));
            const Cost cost = cost_of(id, shape);
            work.dispatches = 1.0;
            work.kernels = {operation};
            if (cost.is_costed())
                work.cost = RowCost{static_cast<double>(cost.flops), read_bytes, written_bytes};
        }

        /** @brief States in work one launch of a GEMM kernel that reads A and B and writes C. */
        inline void state_product_work(RowWork& work, const GemmShape& shape)
        {
            const double bytes = static_cast<double>(Core::bytes_per_element(shape.dtype)) *
                                 static_cast<double>(shape.batch);
            const double m = static_cast<double>(shape.m);
            const double n = static_cast<double>(shape.n);
            const double k = static_cast<double>(shape.k);
            state_kernel_work(work, "blas.lvl3.gemm", shape, (m * k + k * n) * bytes,
                              m * n * bytes);
        }
    } // namespace Bench
} // namespace SushiBLAS
