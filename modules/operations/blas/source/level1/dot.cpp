/**************************************************************************/
/* dot.cpp                                                                */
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
 * @file dot.cpp
 * @brief Defines Level1::dot, dotu and dotc, which record the BLAS DOT, DOTU and DOTC tasks.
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
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas/level1.hpp>
#include <SushiBLAS/blas/blas_task.hpp>

#include "level1_fold.hpp"
#include <SushiBLAS/blas/shape_check.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records result = x^T * y, or x^H * y under the conjugating policy.
         * @tparam Conj Kernels::Unconjugated for DOT and DOTU, Kernels::Conjugated for DOTC.
         */
        template<typename Conj>
        TaskHandle record_dot(TaskRecorder& recorder, const char* op,
                              SushiRuntime::OperationID op_id,
                              const Tensor& x, const Tensor& y, Tensor& result)
        {
            Dispatch::require_dtype(y, x.dtype, op, "y");
            Dispatch::require_operand_storage(x, op, "x");
            Dispatch::require_operand_storage(y, op, "y");
            Dispatch::require_storage(result, op, "result");
            const auto [vx, vy] = Dispatch::check_dot_shapes(x, y, result, op);

            const int64_t n = vx.length;

            OperandSet operands;
            const OperandBinding read_x = operands.bind(x);
            const OperandBinding read_y = operands.bind(y);
            const OperandBinding write_r = operands.bind(result);
            operands.reads(x).reads(y).writes(result);

            const std::size_t scratch_elements = x.storage ? static_cast<std::size_t>(n) : 0;
            const std::optional<ScratchLender> scratch_lender =
                Internal::blas_scratch_lender(recorder);

            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(op, op_id)
                    .shape(ReductionShape{n, 1, x.dtype})
                    .fixed_work(ScratchLender::K_KEEPS_RECORDED_LEASES);

            const int64_t incx = vx.increment;
            const int64_t incy = vy.increment;

            // On a sharing engine the task states the shared fold beside its whole run.
            TaskDescription description = metadata.get();
            OperandSet declared = operands;
            Internal::state_level1_fold<Internal::DotFold<Conj>>(recorder, description, declared, x.dtype, n,
                std::array<Dispatch::LeafFoldInput, 2>{{Dispatch::LeafFoldInput{read_x, incx}, Dispatch::LeafFoldInput{read_y, incy}}}, write_r);

            return Internal::execute_blas_task(recorder, description, declared, x.dtype,
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    auto pX = operand_address<const T>(pointers, read_x);
                    auto pY = operand_address<const T>(pointers, read_y);
                    auto pR = operand_address<T>(pointers, write_r);

                    const std::size_t scratch_bytes = Internal::level1_scratch_bytes(
                        dispatcher.profile(), scratch_elements, Kernels::SYCL::K_LEVEL1_PARTIAL_BYTES);
                    const ScratchBuffer scratch =
                        Internal::lease_blas_scratch(scratch_lender, scratch_bytes, dispatcher);
                    const Reduce::FoldCounter fold_counter{
                        scratch.is_empty() ? nullptr : scratch.fold_counter()};
                    return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::dot<T, Policy>(n, pX, incx, pY, incy, pR);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                        {
                            return Kernels::SYCL::dot<T, Policy>(q2, n, pX, incx, pY, incy, pR,
                                                                 scratch.data(), scratch.bytes(),
                                                                 deps2, fold_counter);
                        }));
                });
        }
    } // namespace

    TaskHandle Level1::dot(const Tensor& x, const Tensor& y, Tensor& result)
    {
        const char* const op = "blas.lvl1.dot";

        Dispatch::require_real_dtype(x, op, "x", "dotu or dotc");
        return record_dot<Kernels::Unconjugated>(recorder_, op, "blas.lvl1.dot"_op, x, y, result);
    }

    TaskHandle Level1::dotu(const Tensor& x, const Tensor& y, Tensor& result)
    {
        if (!Core::is_complex_dtype(x.dtype))
            return dot(x, y, result);

        return record_dot<Kernels::Unconjugated>(recorder_, "blas.lvl1.dotu", "blas.lvl1.dotu"_op,
                                                 x, y, result);
    }

    TaskHandle Level1::dotc(const Tensor& x, const Tensor& y, Tensor& result)
    {
        if (!Core::is_complex_dtype(x.dtype))
            return dot(x, y, result);

        return record_dot<Kernels::Conjugated>(recorder_, "blas.lvl1.dotc", "blas.lvl1.dotc"_op,
                                               x, y, result);
    }
} // namespace SushiBLAS
