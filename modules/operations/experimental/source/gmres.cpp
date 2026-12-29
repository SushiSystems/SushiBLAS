/**************************************************************************/
/* gmres.cpp                                                              */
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
 * @file gmres.cpp
 * @brief Defines LinalgOps::gmres, which records a restarted, block-Jacobi preconditioned GMRES
 * solve over a workspace leased once at record time.
 * @author Mustafa Garip
 */

#include <string>
#include <optional>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/linalg_kernels/linalg.hpp>

#include <SushiBLAS/experimental/lapack/linalg.hpp>
#include <SushiBLAS/experimental/dense_operand.hpp>
#include <SushiBLAS/experimental/lapack/linalg_operand_check.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle LinalgOps::gmres(const Tensor& matrix, const Tensor& rhs, Tensor& solution,
                                Tensor& iterations, Tensor& residual, const GmresOptions& options)
    {
        static constexpr const char* NAME = "linalg.gmres";

        Dispatch::require_operation_options(options.node, NAME);
        const std::size_t n = Internal::check_gmres_operands(
            Dispatch::placed(matrix), Dispatch::placed(rhs), Dispatch::placed(solution),
            Dispatch::placed(iterations), Dispatch::placed(residual), options, NAME);

        Kernels::GmresSettings settings;
        settings.restart = options.restart;
        settings.max_iterations = options.max_iterations;
        settings.relative_tolerance = options.relative_tolerance;
        settings.block_size = options.block_size;

        OperandSet operands;
        operands.reads(matrix).reads(rhs).updates(solution).writes(iterations).writes(residual);

        const std::size_t element_bytes =
            matrix.dtype == Core::DataType::Float64 ? sizeof(double) : sizeof(float);
        const Kernels::GmresLayout layout(
            n, settings.restart, settings.block_size,
            Kernels::gmres_group_bound(n, settings.block_size, element_bytes));
        const std::size_t workspace_bytes = matrix.storage ? layout.bytes(element_bytes) : 0;
        const std::optional<ScratchLender> workspace_lender =
            Internal::blas_scratch_lender(recorder_);
        const OperandBinding read_matrix = operands.bind(matrix);
        const OperandBinding read_rhs = operands.bind(rhs);
        const OperandBinding rw_solution = operands.bind(solution);
        const OperandBinding write_iterations_at = operands.bind(iterations);
        const OperandBinding write_residual = operands.bind(residual);

        const std::string label(options.node.name);
        TaskDescription description;
        description.name = label.c_str();
        description.operation = "linalg.gmres"_op;
        description.determinism = options.node.determinism;
        // A solve on more than one group launches resident groups.
        description.submits_fixed_work =
            ScratchLender::K_KEEPS_RECORDED_LEASES && layout.groups <= 1;

        return Internal::execute_typed_task<Dispatch::Domain::Real>(
            recorder_, description, operands, matrix.dtype, "Linear algebra operation",
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> sycl::event
            {
                using T = decltype(scalar_type);
                if constexpr (std::is_same_v<T, float> || std::is_same_v<T, double>)
                {
                    auto a = operand_address<const T>(pointers, read_matrix);
                    auto b = operand_address<const T>(pointers, read_rhs);
                    auto x = operand_address<T>(pointers, rw_solution);
                    auto* write_iterations =
                        operand_address<std::uint32_t>(pointers, write_iterations_at);
                    auto r = operand_address<T>(pointers, write_residual);
                    const ScratchBuffer workspace =
                        Internal::lease_blas_scratch(workspace_lender, workspace_bytes, dispatcher);
                    return Internal::return_scratch_after(workspace, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::gmres<T>(a, b, x, write_iterations, r, n,
                                                         settings);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> sycl::event
                        {
                            const Kernels::SYCL::GmresOperands<T> solve{a, b, x,
                                                                        write_iterations, r};
                            return Kernels::SYCL::gmres<T>(q2, solve, layout, settings,
                                                           workspace.data(),
                                                           workspace.fold_counter(), deps2);
                        }));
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
