/**************************************************************************/
/* tbmv.cpp                                                               */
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
 * @file tbmv.cpp
 * @brief Defines Level2::tbmv, which records the BLAS TBMV task.
 * @author Mustafa Garip
 */

#include <vector>
#include <optional>
#include <cstddef>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/tbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tbmv.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>

#include <SushiBLAS/blas/level2.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/band_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    TaskHandle Level2::tbmv(const Tensor& A, Tensor& x, Core::Uplo uplo, int64_t k,
                            Core::Transpose trans, Core::Diag diag)
    {
        const char* const op = "blas.lvl2.tbmv";

        Dispatch::require_flag(uplo, op, "uplo");
        Dispatch::require_flag(trans, op, "trans");
        Dispatch::require_flag(diag, op, "diag");
        Dispatch::require_dtype(x, A.dtype, op, "x");

        const Dispatch::BandOperand a =
            Dispatch::describe_triangle_band_operand(A, uplo, k, op, "A");
        const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
        Dispatch::require_vector_length(vx, a.lines, "the order of A", op, "x");

        const int64_t n = a.lines;

        // The SYCL kernel reads the old x from a snapshot while it writes the new one.
        OperandSet operands;
        const OperandBinding read_A = operands.bind(A);
        const OperandBinding rw_x = operands.bind(x);
        operands.reads(A).updates(x);
        const std::size_t snapshot_bytes = x.storage ? Core::bytes_per_element(A.dtype) * static_cast<std::size_t>(n) : 0;
        const std::optional<ScratchLender> snapshot_lender =
            Internal::blas_scratch_lender(recorder_);

        const int64_t applied = Dispatch::band_elements(n, n, 0, k);
        const Internal::BLASMetadata metadata =
            Internal::BLASMetadata(op, "blas.lvl2.tbmv"_op)
                .flag(uplo)
                .flag(trans)
                .flag(diag)
                .extent(k)
                .shape(MatrixVectorShape{applied, A.dtype})
                .fixed_work(ScratchLender::K_KEEPS_RECORDED_LEASES);

        const Core::Layout layout = a.layout;
        const int64_t lda = a.leading_dimension;
        const int64_t incx = vx.increment;

        return Internal::execute_blas_task(recorder_, metadata.get(), operands, A.dtype,
            [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                const std::vector<sycl::event>& deps,
                const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
            {
                using T = decltype(scalar_type);
                auto pA = operand_address<const T>(pointers, read_A);
                auto px = operand_address<T>(pointers, rw_x);

                const ScratchBuffer snapshot =
                    Internal::lease_blas_scratch(snapshot_lender, snapshot_bytes, dispatcher);
                auto work = static_cast<T*>(snapshot.data());
                return Internal::return_scratch_after(snapshot, dispatcher.run(deps,
                    [=]
                    {
                        Kernels::Reference::tbmv<T>(layout, uplo, trans, diag, n, k, pA, lda, px,
                                                    incx);
                    },
                    [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                    {
                        return Kernels::SYCL::tbmv<T>(q2, layout, uplo, trans, diag, n, k, pA, lda,
                                                      px, incx, work, deps2);
                    }));
            });
    }
} // namespace SushiBLAS
