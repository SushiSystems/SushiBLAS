/**************************************************************************/
/* sbmv.cpp                                                               */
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
 * @file sbmv.cpp
 * @brief Defines Level2::sbmv and Level2::hbmv, which record the BLAS SBMV and HBMV tasks.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <optional>
#include <complex>

#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/sbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/sbmv.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_kernels/matrix_vector_index.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas/level2.hpp>
#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/band_operand.hpp>
#include <SushiBLAS/blas/row_product_part_parameters.hpp>

#include "mirrored_product_part.hpp"

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /**
         * @brief Records y = alpha * A * x + beta * y for a symmetric or Hermitian band A.
         * @tparam Conj Kernels::Unconjugated for SBMV, Kernels::Conjugated for HBMV.
         */
        template<typename Conj>
        TaskHandle record_sbmv(TaskRecorder& recorder, const char* op,
                               SushiRuntime::OperationID op_id,
                               const Tensor& A, const Tensor& x, Tensor& y,
                               Core::Uplo uplo, int64_t k, BLASScalar alpha, BLASScalar beta)
        {
            Dispatch::require_flag(uplo, op, "uplo");
            Dispatch::require_dtype(x, A.dtype, op, "x");
            Dispatch::require_dtype(y, A.dtype, op, "y");
            Dispatch::require_real_scalar(alpha, A.dtype, op, "alpha");
            Dispatch::require_real_scalar(beta, A.dtype, op, "beta");

            const Dispatch::BandOperand a =
                Dispatch::describe_triangle_band_operand(A, uplo, k, op, "A");
            const Dispatch::VectorOperand vx = Dispatch::describe_vector_operand(x, op, "x");
            const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");
            Dispatch::require_vector_length(vx, a.lines, "the order of A", op, "x");
            Dispatch::require_vector_length(vy, a.lines, "the order of A", op, "y");

            OperandSet operands;
            const OperandBinding read_A = operands.bind(A);
            const OperandBinding read_x = operands.bind(x);
            const OperandBinding rw_y = operands.bind(y);
            operands.reads(A).reads(x);
            if (beta.is_zero())
                operands.writes(y);
            else
                operands.updates(y);

            const int64_t applied = Dispatch::band_elements(a.lines, a.lines, k, k);
            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(op, op_id)
                    .scalar(alpha)
                    .scalar(beta)
                    .flag(uplo)
                    .extent(k)
                    .shape(MatrixVectorShape{applied, A.dtype})
                    .fixed_work(ScratchLender::K_KEEPS_RECORDED_LEASES);

            const Core::Layout layout = a.layout;
            const int64_t n = a.lines;
            const int64_t lda = a.leading_dimension;
            const int64_t incx = vx.increment;
            const int64_t incy = vy.increment;
            const int64_t longest_row = Kernels::Indexing::band_row_length(n, k, k);

            TaskDescription description = metadata.get();
            Dispatch::RowProductGeometry geometry;
            geometry.m = n;
            geometry.n = n;
            geometry.lda = lda;
            geometry.incx = incx;
            geometry.incy = incy;
            geometry.layout = layout;
            geometry.a = read_A;
            geometry.x = read_x;
            geometry.y = rw_y;
            Dispatch::state_mirrored_product_split<Dispatch::BandMirroredRowProduct<Conj>>(
                description, operands, A.dtype, geometry, Dispatch::MirroredBandRowShape{uplo, k},
                alpha, beta);

            // The body leases the workspace of the tile-once product on the device of its queue.
            const std::optional<ScratchLender> workspace_lender =
                Internal::blas_scratch_lender(recorder);

            return Internal::execute_blas_task(recorder, description, operands, A.dtype,
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    auto pA = operand_address<const T>(pointers, read_A);
                    auto px = operand_address<const T>(pointers, read_x);
                    auto py = operand_address<T>(pointers, rw_y);
                    const T alpha_t = alpha.as<T>();
                    const T beta_t = beta.as<T>();
                    using W = Kernels::Accumulator<T>;
                    const std::size_t workspace_bytes = sizeof(W) * static_cast<std::size_t>(
                        Kernels::SYCL::mirrored_product_lease<T>(n, longest_row));

                    const ScratchBuffer lease = Internal::lease_blas_scratch(
                        workspace_lender, workspace_bytes, dispatcher);
                    auto workspace = static_cast<W*>(lease.data());
                    return Internal::return_scratch_after(lease, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::sbmv<T, Policy>(layout, uplo, n, k, alpha_t, pA,
                                                                lda, px, incx, beta_t, py, incy);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Device::SubmittedEvents
                        {
                            return Kernels::SYCL::sbmv<T, Policy>(q2, layout, uplo, n, k, alpha_t,
                                                                  pA, lda, px, incx, beta_t, py,
                                                                  incy, workspace, deps2);
                        }));
                });
        }
    } // namespace

    TaskHandle Level2::sbmv(const Tensor& A, const Tensor& x, Tensor& y, Core::Uplo uplo,
                            int64_t k, BLASScalar alpha, BLASScalar beta)
    {
        return record_sbmv<Kernels::Unconjugated>(recorder_, "blas.lvl2.sbmv", "blas.lvl2.sbmv"_op,
                                                  A, x, y, uplo, k, alpha, beta);
    }

    TaskHandle Level2::hbmv(const Tensor& A, const Tensor& x, Tensor& y, Core::Uplo uplo,
                            int64_t k, BLASScalar alpha, BLASScalar beta)
    {
        if (!Core::is_complex_dtype(A.dtype))
            return sbmv(A, x, y, uplo, k, alpha, beta);

        return record_sbmv<Kernels::Conjugated>(recorder_, "blas.lvl2.hbmv", "blas.lvl2.hbmv"_op,
                                                A, x, y, uplo, k, alpha, beta);
    }
} // namespace SushiBLAS
