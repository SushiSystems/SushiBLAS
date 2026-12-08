/**************************************************************************/
/* folding_reduction.hpp                                                  */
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
 * @file folding_reduction.hpp
 * @brief Declares FoldingReductionDispatch and execute_folding_reduction, the fixed-order whole-tensor fold.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/task_handle.hpp>
#include <SushiBLAS/engine/operand_check.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/operands/leaf_fold_part.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reference/serial_reduce.hpp>

#include <SushiBLAS/reductions/finalize_width.hpp>
#include <SushiBLAS/reductions/planned_partials.hpp>
#include <SushiBLAS/reductions/scalar_reduction.hpp>
#include <SushiBLAS/reductions/reduction_scratch.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Reads term i of a shared fold as the transform of element i, in the accumulation type.
         * @tparam Transform Callable `(T) -> auto`.
         */
        template<typename Transform>
        struct TransformedTerm
        {
            /** @brief The callable applied to each element. */
            Transform transform;

            /** @brief Returns the reader of the one input in: `(std::size_t i) -> W`. */
            template<typename W, typename T>
            [[nodiscard]] auto reader(const Reduce::LeafReads<T, 1>& in) const
            {
                const Transform apply = transform;
                const Reduce::StridedRead<T> read = in.at[0];
                return [=](std::size_t i) { return static_cast<W>(apply(read(i))); };
            }
        };

        /**
         * @brief Folds a whole tensor as `finalize(fold(transform(t[i])), n)`, on the device or the host.
         * @tparam Accum The Reduce accumulator the fold runs in.
         * @tparam Finalize Returns its value in the type it is handed: double on the host path of a sum.
         * @see modules/operations/MATH_README.md
         */
        template<template<typename> class Accum, typename Transform, typename Finalize>
        class FoldingReductionDispatch final
        {
            public:
                /** @brief Holds the callable applied to each element and the one applied to the fold. */
                FoldingReductionDispatch(Transform transform, Finalize finalize)
                    : transform_(std::move(transform)), finalize_(std::move(finalize))
                {

                }

                /** @brief Submits the fixed-order SYCL fold and returns the events of its kernels. */
                template<typename T, typename W>
                [[nodiscard]] Device::SubmittedEvents operator()(
                    sycl::queue& q, const T* in, T* out, int64_t size, ReductionScratch<W> scratch,
                    const std::vector<sycl::event>& deps) const
                {
                    return Reduce::reduce<Accum>(q, in, out, static_cast<std::size_t>(size),
                                                 scratch.data, scratch.capacity,
                                                 transform_, finalize_, deps, scratch.counter);
                }

                /**
                 * @brief Returns the split of the shared fold over size elements of T, folded in W
                 *        into Out, or nothing when the transform or the finalize do not ride in it.
                 * @see modules/operations/reductions/README.md
                 */
                template<typename T, typename W, typename Out>
                [[nodiscard]] std::optional<StatedSplit> leaf_split(SushiRuntime::OperationID operation,
                                                                    std::size_t size,
                                                                    const LeafFoldBindings<1>& where) const
                {
                    return make_leaf_fold_split<Accum, T, W, Out>(
                        operation, size, where, TransformedTerm<Transform>{transform_}, finalize_);
                }

                /** @brief Runs the serial host fold in index order. */
                template<typename T>
                void reference(const T* in, T* out, int64_t size) const
                {
                    Detail::require_finalize_keeps_width<
                        Finalize, typename Serial::Fold<Accum, T>::Wide>();

                    Serial::reduce<Accum>(in, out, static_cast<std::size_t>(size), transform_,
                                          finalize_);
                }

            private:
                /// @brief The callable applied to each element before the fold.
                Transform transform_;

                /// @brief The callable applied once to the folded value.
                Finalize finalize_;
        };

        /**
         * @brief Records a whole-tensor reduction as `result = finalize(fold(transform(t[i])), n)`.
         * @tparam Accum The Reduce accumulator the fold runs in.
         * @param transform Callable `(auto x) -> auto`, applied to each element before the fold.
         * @param finalize Callable `(auto value, std::size_t n) -> auto`, applied once; value is double on the host path of a sum.
         * @throws std::invalid_argument as execute_reduction does.
         * @see modules/operations/MATH_README.md
         */
        template<template<typename> class Accum, typename Transform, typename Finalize>
        TaskHandle execute_folding_reduction(TaskRecorder& recorder, const Tensor& t,
                                             Tensor& result, const char* name,
                                             SushiRuntime::OperationID op_id, Transform transform,
                                             Finalize finalize)
        {
            require_storage(t, name, "t");
            require_device_dtype(t, name, "t");
            require_storage(result, name, "result");
            require_device_dtype(result, name, "result");

            return execute_reduction(
                recorder, t, result, name, op_id,
                FoldingReductionDispatch<Accum, Transform, Finalize>(std::move(transform),
                                                                     std::move(finalize)),
                planned_partials_for(t));
        }
    } // namespace Dispatch
} // namespace SushiBLAS
