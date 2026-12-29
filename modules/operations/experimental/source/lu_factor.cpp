/**************************************************************************/
/* lu_factor.cpp                                                          */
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
 * @file lu_factor.cpp
 * @brief Defines LinalgOps::lu_factor, which records the batched in-place LU factorisation with
 * partial pivoting.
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
        constexpr const char* K_OPERATION = "linalg.lu_factor";
    } // namespace

    TaskHandle LinalgOps::lu_factor(Tensor& matrices, Tensor& pivots, Tensor& singular,
                                    std::size_t n, std::size_t batch)
    {
        return lu_factor(matrices, pivots, singular, n, batch, OperationOptions{K_OPERATION});
    }

    TaskHandle LinalgOps::lu_factor(Tensor& matrices, Tensor& pivots, Tensor& singular,
                                    std::size_t n, std::size_t batch,
                                    const OperationOptions& options)
    {
        static constexpr const char* NAME = K_OPERATION;

        Dispatch::require_operation_options(options, NAME);
        Internal::check_lu_factor_operands(Dispatch::placed(matrices), Dispatch::placed(pivots),
                                           Dispatch::placed(singular), n, batch, NAME);

        OperandSet operands;
        operands.updates(matrices).writes(pivots).writes(singular);

        const std::string label(options.name);
        TaskDescription description;
        description.name = label.c_str();
        description.operation = "linalg.lu_factor"_op;
        description.determinism = options.determinism;
        description.submits_fixed_work = true;
        description.shape =
            FactorizationShape{static_cast<std::int64_t>(n), static_cast<std::int64_t>(batch),
                               matrices.dtype};

        const OperandBinding bound_matrices = operands.bind(matrices);
        const OperandBinding bound_pivots = operands.bind(pivots);
        const OperandBinding bound_singular = operands.bind(singular);

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, matrices.dtype, "Linear algebra operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
                {
                    T* a = operand_address<T>(pointers, bound_matrices);
                    std::uint32_t* write_pivots =
                        operand_address<std::uint32_t>(pointers, bound_pivots);
                    std::uint32_t* write_singular =
                        operand_address<std::uint32_t>(pointers, bound_singular);
                    return dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::lu_factor<T>(a, write_pivots, write_singular, n,
                                                             batch);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                        {
                            return Kernels::SYCL::lu_factor<T>(q2, a, write_pivots, write_singular,
                                                               n, batch, deps2);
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
