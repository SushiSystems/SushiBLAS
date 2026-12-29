/**************************************************************************/
/* dispatch.hpp                                                           */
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
 * @file dispatch.hpp
 * @brief Declares the GEMM executor of the dispatch seam and the epilogue bundle it accepts.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <memory>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <SushiRuntime/region/buffer_region.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/scalar.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_packed.hpp>
#include <SushiBLAS/blas_seam_kernels/reference/level3/gemm.hpp>

#include <SushiBLAS/blas/blas_task.hpp>
#include <SushiBLAS/blas/gemm_recording.hpp>
#include <SushiBLAS/blas/gemm_plan_lease.hpp>
#include <SushiBLAS/blas/gemm_split.hpp>
#include <SushiBLAS/blas/gemm_epilogue_binding.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Holds a GEMM epilogue functor with the tensors it reads and writes.
         * @tparam Epilogue Callable `(T value, int64_t row, int64_t col, pointers...) -> T`; a read
         *         is handed as `const T*` and a write as `T*`, in declaration order.
         * @tparam Accesses One Detail::EpilogueRead or Detail::EpilogueWrite per declared tensor.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue, typename... Accesses>
        class GemmEpilogue
        {
            public:
                /**
                 * @brief Holds the functor and the tensors declared so far, in declaration order;
                 *        a write among them is not placed, so a GEMM that carries it runs whole.
                 */
                GemmEpilogue(Epilogue functor, const std::array<Tensor, sizeof...(Accesses)>& tensors)
                    : GemmEpilogue(std::move(functor), tensors,
                                   unplaced(tensors, std::index_sequence_for<Accesses...>{}))
                {

                }

                /** @brief Holds the functor, the tensors and what is stated about each, in declaration order. */
                GemmEpilogue(Epilogue functor, const std::array<Tensor, sizeof...(Accesses)>& tensors,
                             const std::array<EpilogueOperandSplit, sizeof...(Accesses)>& splits)
                    : functor_(std::move(functor)), tensors_(tensors), splits_(splits)
                {

                }

                /**
                 * @brief Declares that the epilogue reads operand, handed after the tensors
                 *        declared before it.
                 * @return The bundle with the read added.
                 * @throws std::invalid_argument if operand has no storage.
                 */
                [[nodiscard]] GemmEpilogue<Epilogue, Accesses..., Detail::EpilogueRead>
                reads(const Tensor& operand) const
                {
                    require_declared_storage(operand, "reads");
                    EpilogueOperandSplit split;
                    split.element_span = operand.element_span();
                    return GemmEpilogue<Epilogue, Accesses..., Detail::EpilogueRead>(
                        functor_, with(operand, std::index_sequence_for<Accesses...>{}),
                        with_split(split, std::index_sequence_for<Accesses...>{}));
                }

                /**
                 * @brief Declares that the epilogue writes operand, handed after the tensors
                 *        declared before it, at places it does not state; a GEMM that carries
                 *        the bundle runs whole.
                 * @return The bundle with the write added.
                 * @throws std::invalid_argument if operand has no storage.
                 */
                [[nodiscard]] GemmEpilogue<Epilogue, Accesses..., Detail::EpilogueWrite>
                writes(const Tensor& operand) const
                {
                    require_declared_storage(operand, "writes");
                    EpilogueOperandSplit split;
                    split.written = true;
                    split.element_span = operand.element_span();
                    return GemmEpilogue<Epilogue, Accesses..., Detail::EpilogueWrite>(
                        functor_, with(operand, std::index_sequence_for<Accesses...>{}),
                        with_split(split, std::index_sequence_for<Accesses...>{}));
                }

                /**
                 * @brief Declares that the epilogue writes operand only at element (row, col) of
                 *        C, row * row_stride + col * column_stride elements from its pointer.
                 * @return The bundle with the write added.
                 * @throws std::invalid_argument if operand has no storage.
                 * @see modules/operations/blas/README.md
                 */
                [[nodiscard]] GemmEpilogue<Epilogue, Accesses..., Detail::EpilogueWrite>
                writes_at(const Tensor& operand, std::int64_t row_stride, std::int64_t column_stride) const
                {
                    require_declared_storage(operand, "writes_at");
                    EpilogueOperandSplit split;
                    split.written = true;
                    split.placed = true;
                    split.row_stride = row_stride;
                    split.column_stride = column_stride;
                    split.element_span = operand.element_span();
                    return GemmEpilogue<Epilogue, Accesses..., Detail::EpilogueWrite>(
                        functor_, with(operand, std::index_sequence_for<Accesses...>{}),
                        with_split(split, std::index_sequence_for<Accesses...>{}));
                }

                /** @brief Returns the functor, the only part that reaches the device. */
                [[nodiscard]] const Epilogue& functor() const noexcept
                {
                    return functor_;
                }

                /** @brief Returns the declared tensors, in declaration order. */
                [[nodiscard]] const std::array<Tensor, sizeof...(Accesses)>& tensors() const noexcept
                {
                    return tensors_;
                }

                /** @brief Returns what is stated about each declared tensor, in declaration order. */
                [[nodiscard]] const std::array<EpilogueOperandSplit, sizeof...(Accesses)>& splits() const noexcept
                {
                    return splits_;
                }

                /** @brief Declares each tensor as read or written in operands, in declaration order. */
                void declare_into(OperandSet& operands) const
                {
                    constexpr std::array<bool, sizeof...(Accesses)> is_write{
                        std::is_same_v<Accesses, Detail::EpilogueWrite>...};
                    for (std::size_t k = 0; k < sizeof...(Accesses); ++k)
                    {
                        if (is_write[k])
                            operands.writes(tensors_[k]);
                        else
                            operands.reads(tensors_[k]);
                    }
                }

            private:
                /** @brief Returns the declared tensors with operand after them. */
                template<std::size_t... K>
                [[nodiscard]] std::array<Tensor, sizeof...(Accesses) + 1>
                with(const Tensor& operand, std::index_sequence<K...>) const
                {
                    return std::array<Tensor, sizeof...(Accesses) + 1>{tensors_[K]..., operand};
                }

                /** @brief Returns what is stated about the declared tensors with split after them. */
                template<std::size_t... K>
                [[nodiscard]] std::array<EpilogueOperandSplit, sizeof...(Accesses) + 1>
                with_split(const EpilogueOperandSplit& split, std::index_sequence<K...>) const
                {
                    return std::array<EpilogueOperandSplit, sizeof...(Accesses) + 1>{splits_[K]..., split};
                }

                /** @brief Returns each tensor as read or as a write that is not placed, from Accesses. */
                template<std::size_t... K>
                [[nodiscard]] static std::array<EpilogueOperandSplit, sizeof...(Accesses)>
                unplaced(const std::array<Tensor, sizeof...(Accesses)>& tensors, std::index_sequence<K...>)
                {
                    return std::array<EpilogueOperandSplit, sizeof...(Accesses)>{EpilogueOperandSplit{
                        std::is_same_v<Accesses, Detail::EpilogueWrite>, false, 0, 0,
                        tensors[K].storage ? tensors[K].element_span() : 0}...};
                }

                /**
                 * @brief Throws if a declared tensor has no storage, so its region keys on nothing.
                 * @param direction "reads" or "writes", for the message.
                 */
                static void require_declared_storage(const Tensor& operand, const char* direction)
                {
                    if (!operand.storage)
                        Detail::throw_operand_error("Dispatch::GemmEpilogue", direction,
                                                    "was given a tensor without storage; its "
                                                    "region keys on no allocation, so the "
                                                    "declaration would order it against nothing");
                }

                /// @brief The epilogue functor.
                Epilogue functor_;

                /// @brief The tensors the functor is handed, in declaration order.
                std::array<Tensor, sizeof...(Accesses)> tensors_;

                /// @brief What is stated about each tensor, in declaration order.
                std::array<EpilogueOperandSplit, sizeof...(Accesses)> splits_;
        };

        /**
         * @brief Bundles functor into a GemmEpilogue that declares nothing yet.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue>
        [[nodiscard]] inline GemmEpilogue<Epilogue> gemm_epilogue(Epilogue functor)
        {
            return GemmEpilogue<Epilogue>(std::move(functor), std::array<Tensor, 0>{});
        }

        namespace Detail
        {
            /**
             * @brief Holds the floating-point operations a GEMM epilogue does on each element of C.
             *
             * An epilogue states it as `static constexpr std::uint32_t K_FLOPS_PER_ELEMENT`; one
             * that states none counts 0, which is the identity epilogue's cost and a lower bound
             * for any other.
             * @see modules/foundation/cost/README.md
             */
            template<typename Epilogue, typename = void>
            struct EpilogueFlops
            {
                /// @brief The count an epilogue with no stated cost takes.
                static constexpr std::uint32_t value = 0;
            };

            /** @brief Reads the count an epilogue states. */
            template<typename Epilogue>
            struct EpilogueFlops<Epilogue, std::void_t<decltype(Epilogue::K_FLOPS_PER_ELEMENT)>>
            {
                /// @brief The count the epilogue states.
                static constexpr std::uint32_t value = Epilogue::K_FLOPS_PER_ELEMENT;
            };

            /** @brief Reads the count of the functor a bundle carries. */
            template<typename Epilogue, typename... Accesses>
            struct EpilogueFlops<GemmEpilogue<Epilogue, Accesses...>> : EpilogueFlops<Epilogue>
            {
            };

            /** @brief Adds nothing, because a bare epilogue declares no operands. */
            template<typename Epilogue>
            inline void append_epilogue_access(const Epilogue&, GemmEpilogueAccess&)
            {

            }

            /** @brief Adds a bundle's declared operands and the tensors its functor is handed. */
            template<typename Epilogue, typename... Accesses>
            inline void append_epilogue_access(const GemmEpilogue<Epilogue, Accesses...>& bundle,
                                               GemmEpilogueAccess& access)
            {
                bundle.declare_into(access.operands);
                access.handed.assign(bundle.tensors().begin(), bundle.tensors().end());
                access.splits.assign(bundle.splits().begin(), bundle.splits().end());
            }

            /** @brief Returns a bare epilogue with no binding, for a task that hands it nothing. */
            template<typename Epilogue>
            [[nodiscard]] inline BoundGemmEpilogue<Epilogue> bound_epilogue(
                const Epilogue& epilogue, const std::vector<OperandBinding>&)
            {
                return BoundGemmEpilogue<Epilogue>(epilogue, std::array<OperandBinding, 0>{});
            }

            /**
             * @brief Returns a bundle's functor with the binding of each tensor it is handed.
             * @param bindings What prepare_gemm bound for the bundle's tensors, in declaration order.
             * @throws std::runtime_error when bindings holds another count than the bundle declares.
             */
            template<typename Epilogue, typename... Accesses>
            [[nodiscard]] inline BoundGemmEpilogue<Epilogue, Accesses...> bound_epilogue(
                const GemmEpilogue<Epilogue, Accesses...>& bundle,
                const std::vector<OperandBinding>& bindings)
            {
                SB_THROW_IF(bindings.size() != sizeof...(Accesses),
                            "a GEMM epilogue declares {} tensors but was handed {} bindings",
                            sizeof...(Accesses), bindings.size());
                std::array<OperandBinding, sizeof...(Accesses)> held{};
                for (std::size_t k = 0; k < sizeof...(Accesses); ++k)
                    held[k] = bindings[k];
                return BoundGemmEpilogue<Epilogue, Accesses...>(bundle.functor(), held);
            }

            /** @brief Returns the epilogue a part of a bare functor's GEMM carries: the functor. */
            template<typename Epilogue, typename Bound>
            [[nodiscard]] inline const Epilogue& split_epilogue(const Epilogue& epilogue, const Bound&) noexcept
            {
                return epilogue;
            }

            /** @brief Returns the epilogue a part of a bundle's GEMM carries: the bound functor. */
            template<typename Epilogue, typename... Accesses, typename Bound>
            [[nodiscard]] inline const Bound& split_epilogue(const GemmEpilogue<Epilogue, Accesses...>&,
                                                             const Bound& bound) noexcept
            {
                return bound;
            }
        } // namespace Detail

        /**
         * @brief Returns what an epilogue declares: the tensors a bundle reads and writes, which
         *        its functor is handed, and the flops it states.
         * @see modules/operations/blas/README.md
         */
        template<typename Epilogue>
        [[nodiscard]] inline GemmEpilogueAccess epilogue_access(const Epilogue& epilogue)
        {
            GemmEpilogueAccess access;
            access.flops_per_element = Detail::EpilogueFlops<Epilogue>::value;
            Detail::append_epilogue_access(epilogue, access);
            return access;
        }

        /**
         * @brief Records a GEMM whose task runs the reference kernel or the SYCL kernel, with the
         *        epilogue applied to each element of C.
         * @tparam Dom The element types the task instantiates its kernels for.
         * @tparam Epilogue A bare functor or a GemmEpilogue bundle; only its functor and the
         *         bindings of its tensors enter the kernel closure.
         * @see modules/operations/blas/README.md
         */
        template<Domain Dom, typename Epilogue>
        class KernelGemmPort final : public GemmTaskPort
        {
            public:
                /** @brief Holds the epilogue the kernels apply. */
                explicit KernelGemmPort(Epilogue epilogue)
                    : epilogue_(std::move(epilogue))
                {

                }

                /** @brief Records gemm as one task over the reference and SYCL kernels. */
                TaskHandle record(TaskRecorder& recorder, const PreparedGemm& gemm) override
                {
                    const auto bound_epilogue = Detail::bound_epilogue(epilogue_,
                                                                       gemm.epilogue_bindings);
                    const int64_t m = gemm.geometry.m;
                    const int64_t n = gemm.geometry.n;
                    const int64_t k = gemm.geometry.k;
                    const int64_t batch_size = gemm.geometry.batch_size;
                    const Internal::GemmPlanLease planned = plan_prepared_gemm(gemm);
                    const int64_t str_a = gemm.geometry.stride_a;
                    const int64_t str_b = gemm.geometry.stride_b;
                    const int64_t str_c = gemm.geometry.stride_c;
                    const int64_t lda = gemm.geometry.a.leading_dimension;
                    const int64_t ldb = gemm.geometry.b.leading_dimension;
                    const int64_t ldc = gemm.geometry.c.leading_dimension;
                    const Core::Layout layout = gemm.layout;
                    const Core::Transpose transA = gemm.trans_a;
                    const Core::Transpose transB = gemm.trans_b;
                    const BLASScalar alpha = gemm.alpha;
                    const BLASScalar beta = gemm.beta;
                    const GemmBindings bindings = gemm.bindings;

                    TaskDescription description = gemm.description;
                    description.submits_fixed_work =
                        gemm.home_profile != nullptr &&
                        planned.fits_command_graph(*gemm.home_profile);
                    require_domain<Dom>(gemm.dtype, "BLAS operation", description.name);
                    if (gemm_states_split(gemm.operands.has_device_only_operand()))
                    {
                        with_element_type<Dom>(
                            gemm.dtype, "BLAS operation", description.name,
                            [&](auto tag)
                            {
                                using T = typename decltype(tag)::type;
                                const std::optional<StatedSplit> split = make_gemm_split<T>(
                                    gemm.geometry, layout, transA, transB, alpha.as<T>(),
                                    beta.as<T>(), Detail::split_epilogue(epilogue_, bound_epilogue),
                                    bindings, description.operation, gemm.epilogue_split);
                                if (split)
                                    description.state_split(*split);
                            });
                    }

                    return Internal::execute_blas_task<Dom>(recorder, description,
                        gemm.operands, gemm.dtype,
                        [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                            const std::vector<sycl::event>& deps,
                            const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                        {
                            using T = decltype(scalar_type);

                            const GemmOperands<T> operands = bound_gemm_operands<T>(pointers,
                                                                                    bindings);
                            // Position zero gives a whole run the kernels a part of it runs.
                            const auto kernel_epilogue = Detail::offset_epilogue<T>(
                                bound_epilogue.resolve(pointers), 0, 0);
                            const T* pA = operands.a;
                            const T* pB = operands.b;
                            T* pC = operands.c;
                            const T alpha_t = alpha.as<T>();
                            const T beta_t = beta.as<T>();

                            const Internal::PlannedScratch drawn = planned.lease(dispatcher);
                            const Kernels::ProductPlan plan = drawn.plan;
                            const ScratchBuffer scratch = drawn.scratch;

                            return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                                [=]
                                {
                                    Kernels::Reference::gemm<T>(layout, transA, transB, m, n, k,
                                                                alpha_t, pA, lda, str_a, pB, ldb,
                                                                str_b, beta_t, pC, ldc, str_c,
                                                                batch_size, kernel_epilogue);
                                },
                                [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                                    -> Device::SubmittedEvents
                                {
                                    // The plan for this queue's device runs; only the lease is checked here.
                                    return Kernels::SYCL::gemm_planned<T>(
                                        q2, plan, layout, transA, transB, m, n, k, alpha_t, pA,
                                        lda, str_a, pB, ldb, str_b, beta_t, pC, ldc, str_c,
                                        batch_size, scratch.data(), scratch.bytes(), deps2,
                                        kernel_epilogue, scratch.fold_counter());
                                }));

                        });
                }

            private:
                /// @brief The bare functor or the bundle the kernels apply.
                Epilogue epilogue_;
        };

        /**
         * @brief Records `C = epilogue(alpha * op(A) * op(B) + beta * C, row, col)` as one task.
         * @param C Must not overlap A or B.
         * @param epilogue `(T, int64_t row, int64_t col) -> T` or a GemmEpilogue; never throws.
         * @throws std::invalid_argument on an operand, flag or scalar the call does not accept.
         * @warning A bare functor that hides a pointer is neither kept alive nor host-checked.
         * @see modules/operations/blas/README.md
         */
        template<Domain Dom = Domain::Real, typename Epilogue>
        TaskHandle execute_gemm(TaskRecorder& recorder, const Tensor& A, const Tensor& B, Tensor& C,
                                Core::Transpose transA, Core::Transpose transB,
                                BLASScalar alpha, BLASScalar beta,
                                const char* name, SushiRuntime::OperationID op_id,
                                Epilogue epilogue)
        {
            KernelGemmPort<Dom, Epilogue> port(epilogue);

            return record_gemm(port, recorder, A, B, C, transA, transB, alpha, beta, name, op_id,
                               Dom == Domain::Real, epilogue_access(epilogue));
        }
    } // namespace Dispatch
} // namespace SushiBLAS
