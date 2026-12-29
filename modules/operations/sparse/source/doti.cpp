/**************************************************************************/
/* doti.cpp                                                               */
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
 * @file doti.cpp
 * @brief Defines SparseOps::doti, dotui and dotci, which record the sparse dot product tasks.
 * @author Mustafa Garip
 */

#include <tuple>
#include <vector>
#include <optional>
#include <complex>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/sparse_kernels/sparse.hpp>
#include <SushiBLAS/core/traits.hpp>
#include <SushiBLAS/engine/task.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/operands/leaf_fold_bindings.hpp>
#include <SushiBLAS/operands/leaf_fold_part.hpp>
#include <SushiBLAS/operands/shared_fold.hpp>
#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/operands/scalar_result.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/operands/blas_metadata.hpp>
#include <SushiBLAS/operands/argument_check.hpp>
#include <SushiBLAS/operands/vector_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/sparse/sparse.hpp>
#include <SushiBLAS/sparse/sparse_vector_operand.hpp>

namespace SushiBLAS
{
    using namespace SushiRuntime::Literals;

    namespace
    {
        /** @brief Names the compensated sum of W: the complex one for a complex W. */
        template<typename W>
        using DotiSum = std::conditional_t<Core::is_complex_v<W>, Reduce::CompensatedComplexSum<W>,
                                           Reduce::CompensatedSum<W>>;

        /**
         * @brief States on description the shared fold of a sparse dot product: the values and the
         *        positions of x read as bands of its leaves, y read whole, binding its slots to
         *        operands, as state_shared_fold decides.
         * @tparam Index int32_t or int64_t.
         * @tparam Conj Kernels::Unconjugated for DOTI and DOTUI, Kernels::Conjugated for DOTCI.
         * @see modules/operations/sparse/README.md
         */
        template<typename Index, typename Conj>
        void state_doti_fold(TaskRecorder& recorder, TaskDescription& description, OperandSet& operands,
                             Core::DataType dtype, const Dispatch::SparseVectorOperand& sx,
                             const OperandBinding& read_x, const OperandBinding& read_indices,
                             const OperandBinding& read_y, int64_t incy, const OperandBinding& write_result)
        {
            Dispatch::require_domain<Dispatch::Domain::RealAndComplex>(dtype, "Sparse operation", description.name);
            Dispatch::with_element_type<Dispatch::Domain::RealAndComplex>(
                dtype, "Sparse operation", description.name,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    using Fold = Dispatch::LeafFoldDispatch<DotiSum,
                                                            Kernels::SYCL::SparseDotTerm<Kernels::ConjugationFor<T, Conj>>,
                                                            Kernels::SYCL::SameValue>;
                    const auto inputs = std::make_tuple(
                        Dispatch::BandFoldInput<T>{Dispatch::LeafFoldInput{read_x, 1}},
                        Dispatch::BandFoldInput<Index>{Dispatch::LeafFoldInput{read_indices, 1}},
                        Dispatch::WholeFoldInput<T>{Dispatch::LeafFoldInput{read_y, incy},
                                                    static_cast<std::uint64_t>(sx.size)});
                    (void)Dispatch::state_shared_fold<Reduce::AccumulationOf<T>, T>(
                        recorder, description, operands, Fold{{sx.first_index}, {}}, sx.nnz, inputs, write_result);
                });
        }

        /**
         * @brief Records one sparse dot product task for positions of type Index.
         * @tparam Index int32_t or int64_t.
         * @tparam Conj Kernels::Unconjugated for DOTI and DOTUI, Kernels::Conjugated for DOTCI.
         * @pre The operands have passed the checks of record_doti.
         */
        template<typename Index, typename Conj>
        TaskHandle record_doti_task(TaskRecorder& recorder, const char* op,
                                    SushiRuntime::OperationID op_id, const SparseVector& x,
                                    const Dispatch::SparseVectorOperand& sx, const Tensor& y,
                                    int64_t incy, Tensor& result)
        {
            OperandSet operands;
            const OperandBinding read_indices = operands.bind(x.indices);
            const OperandBinding read_x = operands.bind(x.values);
            const OperandBinding read_y = operands.bind(y);
            const OperandBinding write_result = operands.bind(result);
            operands.reads(x.indices).reads(x.values).reads(y, sx.nnz).writes(result);

            const std::size_t scratch_elements =
                x.values.storage ? static_cast<std::size_t>(sx.nnz) : 0;
            const std::optional<ScratchLender> scratch_lender =
                Internal::blas_scratch_lender(recorder);

            const Internal::BLASMetadata metadata =
                Internal::BLASMetadata(op, op_id)
                    .shape(ReductionShape{sx.nnz, 1, x.values.dtype})
                    .fixed_work(ScratchLender::K_KEEPS_RECORDED_LEASES);

            const int64_t count = sx.nnz;
            const int64_t extent = sx.size;
            const int64_t first_index = sx.first_index;

            // On a sharing engine the task states the shared fold beside its whole run.
            TaskDescription description = metadata.get();
            OperandSet declared = operands;
            state_doti_fold<Index, Conj>(recorder, description, declared, x.values.dtype, sx, read_x, read_indices,
                                         read_y, incy, write_result);

            return Internal::execute_typed_task(recorder, description, declared, x.values.dtype,
                                                "Sparse operation",
                [=](auto scalar_type, const KernelPairDispatcher& dispatcher,
                    const std::vector<sycl::event>& deps,
                    const SushiRuntime::BoundOperands& pointers) -> Device::SubmittedEvents
                {
                    using T = decltype(scalar_type);
                    using Policy = Kernels::ConjugationFor<T, Conj>;
                    const Kernels::IndexList<Index> positions{
                        count, extent, first_index,
                        operand_address<const Index>(pointers, read_indices)};
                    auto px = operand_address<const T>(pointers, read_x);
                    auto py = operand_address<const T>(pointers, read_y);
                    auto pr = operand_address<T>(pointers, write_result);

                    const std::size_t scratch_bytes =
                        Internal::level1_scratch_bytes(dispatcher.profile(), scratch_elements,
                                                       Kernels::SYCL::K_LEVEL1_PARTIAL_BYTES);
                    const ScratchBuffer scratch =
                        Internal::lease_blas_scratch(scratch_lender, scratch_bytes, dispatcher);
                    const Reduce::FoldCounter fold_counter{
                        scratch.is_empty() ? nullptr : scratch.fold_counter()};
                    return Internal::return_scratch_after(scratch, dispatcher.run(deps,
                        [=]
                        {
                            Kernels::Reference::doti<T, Index, Policy>(px, positions, py, incy,
                                                                       pr);
                        },
                        [=](sycl::queue& q2, const std::vector<sycl::event>& deps2)
                            -> Device::SubmittedEvents
                        {
                            return Kernels::SYCL::doti<T, Index, Policy>(q2, px, positions, py,
                                                                         incy, pr, scratch.data(),
                                                                         scratch.bytes(), deps2,
                                                                         fold_counter);
                        }));
                });
        }

        /**
         * @brief Checks the operands of a sparse dot product and records its task.
         * @tparam Conj Kernels::Unconjugated for DOTI and DOTUI, Kernels::Conjugated for DOTCI.
         */
        template<typename Conj>
        TaskHandle record_doti(TaskRecorder& recorder, const char* op,
                               SushiRuntime::OperationID op_id, const SparseVector& x,
                               const Tensor& y, Tensor& result)
        {
            Dispatch::require_dtype(y, x.values.dtype, op, "y");

            const Dispatch::SparseVectorOperand sx = Dispatch::describe_sparse_vector(x, op, "x");
            const Dispatch::VectorOperand vy = Dispatch::describe_vector_operand(y, op, "y");
            Dispatch::require_vector_length(vy, sx.size, "the size of x", op, "y");
            Internal::require_scalar_result(result, x.values.dtype, op);

            if (x.indices.dtype == Core::DataType::Int32)
                return record_doti_task<int32_t, Conj>(recorder, op, op_id, x, sx, y, vy.increment,
                                                       result);
            return record_doti_task<int64_t, Conj>(recorder, op, op_id, x, sx, y, vy.increment,
                                                   result);
        }
    } // namespace

    TaskHandle SparseOps::doti(const SparseVector& x, const Tensor& y, Tensor& result)
    {
        Dispatch::require_real_dtype(x.values, "sparse.doti", "x", "dotui or dotci");
        return record_doti<Kernels::Unconjugated>(recorder_, "sparse.doti", "sparse.doti"_op, x, y,
                                                  result);
    }

    TaskHandle SparseOps::dotui(const SparseVector& x, const Tensor& y, Tensor& result)
    {
        if (!Core::is_complex_dtype(x.values.dtype))
            return doti(x, y, result);

        return record_doti<Kernels::Unconjugated>(recorder_, "sparse.dotui", "sparse.dotui"_op, x,
                                                  y, result);
    }

    TaskHandle SparseOps::dotci(const SparseVector& x, const Tensor& y, Tensor& result)
    {
        if (!Core::is_complex_dtype(x.values.dtype))
            return doti(x, y, result);

        return record_doti<Kernels::Conjugated>(recorder_, "sparse.dotci", "sparse.dotci"_op, x, y,
                                                result);
    }
} // namespace SushiBLAS
