/**************************************************************************/
/* lu_solve.cpp                                                           */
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
 * @file lu_solve.cpp
 * @brief Defines LinalgOps::lu_solve, which records the in-place solve over the factors
 * lu_factor wrote.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/linalg_kernels/linalg.hpp>

#include <SushiBLAS/experimental/lapack/linalg.hpp>
#include <SushiBLAS/experimental/dense_operand.hpp>
#include <SushiBLAS/experimental/lapack/linalg_operand_check.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /// @brief The operation id, which is also the node's name when a call states none.
        constexpr const char* K_OPERATION = "linalg.lu_solve";
    } // namespace

    TaskHandle LinalgOps::lu_solve(const Tensor& factors, const Tensor& pivots, Tensor& rhs,
                                   std::size_t n, std::size_t rhs_count, std::size_t batch)
    {
        return lu_solve(factors, pivots, rhs, n, rhs_count, batch, OperationOptions{K_OPERATION});
    }

    TaskHandle LinalgOps::lu_solve(const Tensor& factors, const Tensor& pivots, Tensor& rhs,
                                   std::size_t n, std::size_t rhs_count, std::size_t batch,
                                   const OperationOptions& options)
    {
        static constexpr const char* NAME = K_OPERATION;

        Dispatch::require_operation_options(options, NAME);
        Internal::check_lu_solve_operands(Dispatch::placed(factors), Dispatch::placed(pivots),
                                          Dispatch::placed(rhs), n, rhs_count, batch, NAME);

        OperandSet operands;
        operands.reads(factors).reads(pivots).updates(rhs);

        const std::string label(options.name);
        TaskDescription description;
        description.name = label.c_str();
        description.operation = "linalg.lu_solve"_op;
        description.determinism = options.determinism;
        description.submits_fixed_work = true;
        description.shape =
            TriangleShape{static_cast<std::int64_t>(n), static_cast<std::int64_t>(rhs_count),
                          static_cast<std::int64_t>(batch), factors.dtype};

        const OperandBinding bound_factors = operands.bind(factors);
        const OperandBinding bound_pivots = operands.bind(pivots);
        const OperandBinding bound_rhs = operands.bind(rhs);

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, factors.dtype, "Linear algebra operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
                {
                    const T* lu = operand_address<const T>(pointers, bound_factors);
                    const std::uint32_t* read_pivots =
                        operand_address<const std::uint32_t>(pointers, bound_pivots);
                    T* x = operand_address<T>(pointers, bound_rhs);
                    return dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::lu_solve<T>(lu, read_pivots, x, n, rhs_count,
                                                            batch);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                        {
                            return Kernels::SYCL::lu_solve<T>(q2, lu, read_pivots, x, n, rhs_count,
                                                              batch, deps2);
                        });
                }
                else
                {
                    // require_float_dtype admits FLOAT32 and FLOAT64 only.
                    SB_THROW_IF(true, "{} does not support dtype HALF.", NAME);
                    return sycl::event();
                }
            });
    }
} // namespace SushiBLAS
