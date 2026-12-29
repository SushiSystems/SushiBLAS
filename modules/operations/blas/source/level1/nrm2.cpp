/**************************************************************************/
/* nrm2.cpp                                                               */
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
 * @file nrm2.cpp
 * @brief Defines Level1::nrm2, which records the BLAS NRM2 task.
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
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

#include "level1_fold.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level1::nrm2(const Tensor& x, Tensor& result)
    {
        const char* const op = "blas.lvl1.nrm2";

        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
        Internal::require_scalar_result(result, Internal::real_result_dtype(x.dtype), op);

        const int64_t n = vx.length;

        OperandSet operands;
        const OperandBinding read_x = operands.bind(x);
        const OperandBinding write_r = operands.bind(result);
        operands.reads(x).writes(result);

        // A complex element folds as two real values, so the scratch is planned for 2n.
        const std::size_t scratch_elements = x.storage ? static_cast<std::size_t>(n) * (Core::is_complex_dtype(x.dtype) ? 2 : 1) : 0;
        const std::optional<ScratchLender> scratch_lender =
            Internal::blas_scratch_lender(recorder_);

        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl1.nrm2"_op).shape(
                ReductionShape{n, 1, x.dtype}).fixed_work(ScratchLender::K_KEEPS_RECORDED_LEASES);

        const int64_t incx = vx.increment;

        // On a sharing engine the task states the shared fold beside its whole run.
        TaskDescription description = metadata.get();
        OperandSet declared = operands;
        Internal::state_level1_fold<Internal::Nrm2Fold>(recorder_, description, declared, x.dtype, n,
            std::array<Dispatch::LeafFoldInput, 1>{{Dispatch::LeafFoldInput{read_x, incx}}}, write_r);

        return Internal::execute_blas_task(recorder_, description, declared, x.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
            {
                using T = decltype(scalar_type);
                using Real = Kernels::RealType<T>;
                auto pX = operand_address<const T>(pointers, read_x);
                auto pR = operand_address<Real>(pointers, write_r);

                const std::size_t scratch_bytes = Internal::level1_scratch_bytes(
                    dispatcher.profile(), scratch_elements, Kernels::SYCL::K_LEVEL1_PARTIAL_BYTES);
                const ScratchBuffer scratch =
                    Internal::lease_blas_scratch(scratch_lender, scratch_bytes, dispatcher);
                const Reduce::FoldCounter fold_counter{
                    scratch.is_empty() ? nullptr : scratch.fold_counter()};
                return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::nrm2<T>(n, pX, incx, pR);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                    {
                        return Kernels::SYCL::nrm2<T>(q2, n, pX, incx, pR, scratch.data(),
                                                      scratch.bytes(), deps2, fold_counter);
                    }));
            });
    }
} // namespace SushiBLAS
