/**************************************************************************/
/* gemm_recording.hpp                                                     */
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
 * @file gemm_recording.hpp
 * @brief Declares the port that records a checked GEMM call and the in-memory adapter that
 *        records it without a kernel.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstdint>
#include <optional>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/cost/cost_shape.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/tensor_profile.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>

#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/describe_operand_strides.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>

#include <SushiBLAS/blas/shape_check.hpp>
#include <SushiBLAS/blas/gemm_bindings.hpp>
#include <SushiBLAS/blas/gemm_epilogue_split.hpp>
#include <SushiBLAS/blas/gemm_plan_lease.hpp>
#include <SushiBLAS/blas/product_scratch.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Holds the tensors an epilogue declared and the floating-point operations it does
         *        on each element of C.
         * @see modules/operations/blas/README.md
         */
        struct GemmEpilogueAccess
        {
            OperandSet operands;                 /**< What the epilogue reads and writes. */
            std::vector<Tensor> handed;          /**< The tensors the functor is handed, in declaration order. */
            std::vector<EpilogueOperandSplit> splits; /**< What the epilogue states about each handed tensor, in declaration order. */
            std::uint32_t flops_per_element = 0; /**< Operations the epilogue does per element. */
        };

        /**
         * @brief Holds a GEMM call that passed every record-time check: the task description, the
         *        access set, the lender of its panels and the operands the kernel is given.
         * @see modules/operations/blas/README.md
         */
        struct PreparedGemm
        {
            Core::DataType dtype = Core::DataType::Float32;     /**< The element type of A, B and C. */
            TaskDescription description;                        /**< The name, scalars, flags and shape. */
            OperandSet operands;                                /**< A, B and C, and the epilogue's. */
            std::optional<ScratchLender> scratch_lender;        /**< Lends the packed panels or the depth-slice sums at submit; none under ForceReference. */
            /** @brief The Profile of the home device of C; null when C has no storage. */
            const Device::Profile* home_profile = nullptr;
            /** @brief Whether the plan may be stream-K. */
            bool admits_waiting_groups = true;
            /** @brief How the product may round FLOAT32 factors. */
            Core::ProductPrecision precision = Core::ProductPrecision::Float32;
            GemmGeometry geometry;                              /**< The extents and strides. */
            Core::Layout layout = Core::Layout::RowMajor;       /**< The layout of C. */
            Core::Transpose trans_a = Core::Transpose::NoTrans; /**< How A is read. */
            Core::Transpose trans_b = Core::Transpose::NoTrans; /**< How B is read. */
            BLASScalar alpha = 1.0;                             /**< The scale of the product. */
            BLASScalar beta = 0.0;                              /**< The scale of the old C. */
            GemmBindings bindings;                              /**< Where A, B and C sit in the bound operands. */
            std::vector<OperandBinding> epilogue_bindings;      /**< Where each tensor the epilogue is handed sits, in declaration order. */
            GemmEpilogueSplit epilogue_split;                   /**< What the epilogue states about each tensor it is handed, and its binding. */
        };

        /**
         * @brief Returns the plans and the scratch lease of a prepared GEMM, drawn for its extents
         *        and for the strides A and B are read with.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] inline Internal::GemmPlanLease plan_prepared_gemm(const PreparedGemm& gemm)
        {
            const GemmGeometry& g = gemm.geometry;
            return Internal::GemmPlanLease(
                gemm.scratch_lender, gemm.dtype,
                Kernels::ProductProblem{g.m, g.n, g.k, g.batch_size, {},
                                        gemm.admits_waiting_groups, gemm.precision},
                Kernels::describe_operand_strides(
                    Kernels::operand_access(gemm.layout, gemm.trans_a, g.a.leading_dimension),
                    g.stride_a),
                Kernels::describe_operand_strides(
                    Kernels::operand_access(gemm.layout, gemm.trans_b, g.b.leading_dimension),
                    g.stride_b));
        }

        /**
         * @brief Records a prepared GEMM on a recorder; the adapter chooses what the task runs.
         * @see modules/operations/blas/README.md
         */
        class GemmTaskPort
        {
            public:
                GemmTaskPort() = default;
                GemmTaskPort(const GemmTaskPort&) = delete;
                GemmTaskPort& operator=(const GemmTaskPort&) = delete;
                virtual ~GemmTaskPort() = default;

                /**
                 * @brief Records gemm as one task.
                 * @throws std::invalid_argument at record time on a dtype the adapter refuses.
                 */
                virtual TaskHandle record(TaskRecorder& recorder, const PreparedGemm& gemm) = 0;
        };

        /**
         * @brief Records the task of a GEMM with a body that computes nothing, so the access set,
         *        the description and the order of the task can be read with no kernel.
         * @see modules/operations/blas/README.md
         */
        class InMemoryGemmPort final : public GemmTaskPort
        {
            public:
                /** @brief Records gemm with a body that submits no kernel and returns no event. */
                TaskHandle record(TaskRecorder& recorder, const PreparedGemm& gemm) override
                {
                    return recorder.record_pair(
                        gemm.description, gemm.operands, "BLAS operation",
                        [](const KernelPairDispatcher&,
                           const std::vector<sycl::event>&) -> sycl::event
                        {
                            return sycl::event();
                        });
                }
        };

        /**
         * @brief Checks a GEMM call, builds its access set, takes the lender of its panels and
         *        binds A, B, C, then each tensor the epilogue is handed.
         * @param real_only True when the call refuses a complex tensor.
         * @param epilogue What the epilogue declared; empty for a bare functor.
         * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
         * @see modules/operations/blas/README.md
         */
        [[nodiscard]] inline PreparedGemm
        prepare_gemm(TaskRecorder& recorder, const Tensor& A, const Tensor& B, Tensor& C,
                     Core::Transpose transA, Core::Transpose transB,
                     const BLASScalar& alpha, const BLASScalar& beta,
                     const char* name, SushiRuntime::OperationID op_id, bool real_only,
                     const GemmEpilogueAccess& epilogue)
        {
            require_flag(transA, name, "transA");
            require_flag(transB, name, "transB");
            require_dtype(B, A.dtype, name, "B");
            require_dtype(C, A.dtype, name, "C");
            require_real_scalar(alpha, A.dtype, name, "alpha");
            require_real_scalar(beta, A.dtype, name, "beta");

            require_gemm_domain(real_only, A, name);

            require_bound_operand_storage(A, name, "A");
            require_bound_operand_storage(B, name, "B");
            require_bound_operand_storage(C, name, "C");

            PreparedGemm gemm;
            gemm.geometry = check_gemm_shapes(A, B, C, transA, transB, name);
            const GemmGeometry& g = gemm.geometry;

            // C is read unless beta is zero; see modules/operations/blas/README.md.
            gemm.operands.reads(A).reads(B);
            if (beta.is_zero())
                gemm.operands.writes(C);
            else
                gemm.operands.updates(C);
            gemm.operands.merge(epilogue.operands);

            gemm.scratch_lender = Internal::blas_scratch_lender(recorder);
            gemm.admits_waiting_groups = !recorder.expects_command_graph();
            gemm.precision = recorder.product_precision();

            gemm.description = Internal::BLASMetadata(name, op_id)
                                   .scalar(alpha).scalar(beta)
                                   .flag(transA).flag(transB)
                                   .shape(GemmShape{g.m, g.n, g.k, g.batch_size, A.dtype,
                                                    epilogue.flops_per_element})
                                   .get();
            gemm.dtype = A.dtype;
            gemm.layout = g.c.layout;
            gemm.trans_a = transA;
            gemm.trans_b = transB;
            gemm.alpha = alpha;
            gemm.beta = beta;
            if (C.storage)
                gemm.home_profile = &home_profile_of(C);

            gemm.bindings = GemmBindings{gemm.operands.bind(A), gemm.operands.bind(B),
                                         gemm.operands.bind(C)};
            gemm.epilogue_bindings.reserve(epilogue.handed.size());
            for (const Tensor& handed : epilogue.handed)
                gemm.epilogue_bindings.push_back(gemm.operands.bind(handed));
            gemm.epilogue_split = GemmEpilogueSplit{epilogue.splits, gemm.epilogue_bindings};
            return gemm;
        }

        /**
         * @brief Checks a GEMM call and records it through port.
         * @see prepare_gemm
         */
        inline TaskHandle record_gemm(GemmTaskPort& port, TaskRecorder& recorder, const Tensor& A,
                                      const Tensor& B, Tensor& C, Core::Transpose transA,
                                      Core::Transpose transB, const BLASScalar& alpha,
                                      const BLASScalar& beta, const char* name,
                                      SushiRuntime::OperationID op_id, bool real_only,
                                      const GemmEpilogueAccess& epilogue)
        {
            return port.record(recorder, prepare_gemm(recorder, A, B, C, transA, transB, alpha,
                                                      beta, name, op_id, real_only, epilogue));
        }
    } // namespace Dispatch
} // namespace SushiBLAS
