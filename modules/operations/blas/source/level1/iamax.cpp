/**************************************************************************/
/* iamax.cpp                                                              */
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
 * @file iamax.cpp
 * @brief Defines Level1::iamax, which records the BLAS IAMAX task.
 * @author Mustafa Garip
 */

#include <array>
#include <vector>
#include <optional>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/sycl/level1/level1.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/operands/scalar_result.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

#include "level1_fold.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::iamax(const Tensor& x, Tensor& result)
    {
        const char* const op = "blas.lvl1.iamax";

        // The result is an index, so its tensor is INT64 whatever x holds; see modules/operations/README.md.
        Internal::require_scalar_result(result, Core::DataType::Int64, op);
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");

        const int64_t n = vx.length;

        OperandSet operands;
        const OperandBinding read_x = operands.bind(x);
        const OperandBinding write_r = operands.bind(result);
        operands.reads(x).writes(result);

        const std::size_t scratch_elements = x.storage ? static_cast<std::size_t>(n) : 0;
        const std::optional<ScratchLender> scratch_lender =
            Internal::blas_scratch_lender(recorder_);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.iamax"_op).shape(
                ReductionShape{n, 1, x.dtype}).fixed_work(ScratchLender::K_KEEPS_RECORDED_LEASES);

        const int64_t incx = vx.increment;

        // On a sharing engine the task states the shared fold beside its whole run.
        TaskDescription description = metadata.get();
        OperandSet declared = operands;
        Internal::state_level1_fold<Internal::IamaxFold>(recorder_, description, declared, x.dtype, n,
            std::array<Dispatch::LeafFoldInput, 1>{{Dispatch::LeafFoldInput{read_x, incx}}}, write_r);

        return Internal::execute_blas_task(recorder_, description, declared, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
            {
                using T = decltype(scalar_type);
                auto pX = operand_address<const T>(pointers, read_x);
                auto pR = operand_address<int64_t>(pointers, write_r);

                const std::size_t scratch_bytes = Internal::level1_scratch_bytes(
                    dispatcher.profile(), scratch_elements, Kernels::SYCL::K_LEVEL1_PARTIAL_BYTES);
                const ScratchBuffer scratch =
                    Internal::lease_blas_scratch(scratch_lender, scratch_bytes, dispatcher);
                const Reduce::FoldCounter fold_counter{
                    scratch.is_empty() ? nullptr : scratch.fold_counter()};
                return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::iamax<T>(n, pX, incx, pR);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                    {
                        return Kernels::SYCL::iamax<T>(q2, n, pX, incx, pR, scratch.data(),
                                                       scratch.bytes(), deps2, fold_counter);
                    }));
            });
    }
} // namespace SushiBLAS
