/**************************************************************************/
/* tpsv.cpp                                                               */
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
 * @file tpsv.cpp
 * @brief Defines Level2::tpsv, which records the BLAS TPSV task.
 * @author Mustafa Garip
 */

#include <vector>
#include <optional>
#include <cstddef>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/tpsv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tpsv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/chained_sweep_plan.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>

#include <SushiBLAS/blas/level2.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/packed_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level2::tpsv(const Tensor& AP, Tensor& b, Core::Uplo uplo, Core::Transpose trans,
                            Core::Diag diag)
    {
        const char* const op = "blas.lvl2.tpsv";

        Dispatch::require_flag(uplo, op, "uplo");
        Dispatch::require_flag(trans, op, "trans");
        Dispatch::require_flag(diag, op, "diag");
        Dispatch::require_dtype(b, AP.dtype, op, "b");

        const Dispatch::PackedOperand ap = Dispatch::describe_packed_operand(AP, op, "AP");
        const Dispatch::VectorOperand vb = Dispatch::describe_vector_operand(b, op, "b");
        Dispatch::require_vector_length(vb, ap.order, "the order of AP", op, "b");

        const int64_t n = ap.order;
        const int64_t incb = vb.increment;

        OperandSet operands;
        const OperandBinding read_AP = operands.bind(AP);
        const OperandBinding rw_b = operands.bind(b);
        operands.reads(AP).updates(b);

        // The wide solution is addressed like b, so it spans every element b strides over.
        const std::size_t span =
            (n > 0) ? static_cast<std::size_t>((n - 1) * incb + 1) : std::size_t{0};
        const std::size_t work_bytes = b.storage ? Internal::running_solution_bytes(AP.dtype) * span : 0;
        const std::optional<ScratchLender> work_lender =
            Internal::blas_scratch_lender(recorder_);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl2.tpsv"_op).flag(uplo).flag(trans).flag(diag)
                .shape(MatrixVectorShape{Dispatch::packed_elements(n), AP.dtype});

        const Core::Layout layout = ap.layout;

        return Internal::execute_blas_task(recorder_, metadata.get(), operands, AP.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
            {
                using T = decltype(scalar_type);
                auto pAP = operand_address<const T>(pointers, read_AP);
                auto pb = operand_address<T>(pointers, rw_b);

                const std::size_t flags = Kernels::SYCL::chained_sweep_flag_bound(n, 1, 1);
                const ScratchBuffer work = Internal::lease_blas_scratch(
                    work_lender, Internal::triangular_scratch_bytes(work_bytes, flags), dispatcher);
                const Launch::TicketCells cells = Internal::sweep_cells(work, work_bytes, flags);
                return Internal::return_scratch_after(work, dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::tpsv<T>(layout, uplo, trans, diag, n, pAP, pb, incb);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                    {
                        return Kernels::SYCL::tpsv<T>(
                            q2, layout, uplo, trans, diag, n, pAP, pb, incb,
                            static_cast<Kernels::Accumulator<T>*>(work.data()), deps2, cells);
                    }));
            });
    }
} // namespace SushiBLAS
