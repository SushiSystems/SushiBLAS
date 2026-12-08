/**************************************************************************/
/* reduction_task.hpp                                                     */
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
 * @file reduction_task.hpp
 * @brief Declares ReductionTask, the task body of a whole-tensor reduction.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <utility>
#include <type_traits>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/scratch.hpp>
#include <SushiBLAS/engine/scratch_lender.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/kernel_pair_dispatcher.hpp>
#include <SushiBLAS/operands/scratch_lease.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>

#include <SushiBLAS/reductions/planned_partials.hpp>
#include <SushiBLAS/reductions/reduction_scratch.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @brief Reports whether Dispatcher has the host path, `dispatch.reference(in, out, size)`.
             * @see modules/operations/MATH_README.md
             */
            template<typename Dispatcher, typename T, typename Out, typename = void>
            struct has_reference_path : std::false_type {};

            template<typename Dispatcher, typename T, typename Out>
            struct has_reference_path<Dispatcher, T, Out,
                                      std::void_t<decltype(std::declval<const Dispatcher&>().reference(
                                          std::declval<const T*>(), std::declval<Out*>(),
                                          std::declval<int64_t>()))>>
                : std::true_type {};

            /**
             * @brief Runs one whole-tensor reduction on the host or the device, as its mode says.
             * @tparam P The type of one staged partial.
             * @tparam Out The type the result is written in.
             * @tparam Dispatcher Callable as `dispatch(q, in, out, size, ReductionScratch<P>, deps)`
             *         for the SYCL path, with a member `reference(in, out, size)` for the host path.
             * @see modules/operations/MATH_README.md
             */
            template<typename T, typename P, typename Out, typename Dispatcher>
            class ReductionTask final
            {
                /// @brief What the dispatcher's SYCL path returns: the event of its kernel, or the events of all of them.
                using Result = std::decay_t<std::invoke_result_t<
                    const Dispatcher&, sycl::queue&, const T*, Out*, int64_t,
                    ReductionScratch<P>, const std::vector<sycl::event>&>>;

                // The static_assert states the dispatcher contract in a sentence; see modules/operations/MATH_README.md.
                static_assert(has_reference_path<Dispatcher, T, Out>::value,
                              "A reduction dispatcher needs both paths: "
                              "'operator()(sycl::queue&, const T*, Out*, int64_t, "
                              "ReductionScratch<P>, const std::vector<sycl::event>&) const', "
                              "returning a sycl::event or Device::SubmittedEvents, for "
                              "the SYCL fold and 'void reference(const T*, Out*, int64_t) const' "
                              "for the serial host fold. This one has no reference(); a lambda "
                              "cannot be a dispatcher, write a class.");

                public:
                    /**
                     * @brief Holds everything the body needs at execute time.
                     * @param lender Lends the partials at submit; none under ForceReference.
                     */
                    ReductionTask(OperandBinding in, OperandBinding out, int64_t size,
                                  std::optional<ScratchLender> lender, PlannedPartials partials,
                                  Dispatcher dispatch)
                        : in_(in), out_(out), size_(size), lender_(std::move(lender)),
                          partials_(partials), dispatch_(std::move(dispatch))
                    {

                    }

                    /**
                     * @brief Runs the serial host fold under ForceReference, else leases the
                     *        partials the device of the queue plans and submits the kernels, the
                     *        fold counter of the lease handed to them.
                     */
                    Result operator()(const KernelPairDispatcher& pair,
                                      const std::vector<sycl::event>& deps,
                                      const SushiRuntime::BoundOperands& pointers) const
                    {
                        const T* in = operand_address<const T>(pointers, in_);
                        Out* out = operand_address<Out>(pointers, out_);
                        const std::size_t partials = lender_ ? partials_.on(pair.profile()) : 0;
                        const ScratchBuffer scratch =
                            lender_ ? lender_->lease(partials * sizeof(P), pair) : ScratchBuffer();

                        const Reduce::FoldCounter counter{
                            scratch.is_empty() ? nullptr : scratch.fold_counter()};

                        Result done = pair.run(deps,
                            [&] { dispatch_.reference(in, out, size_); },
                            [&](sycl::queue& q2, const std::vector<sycl::event>& deps2) -> Result
                            {
                                return dispatch_(q2, in, out, size_,
                                                 ReductionScratch<P>{
                                                     static_cast<P*>(scratch.data()), partials,
                                                     counter},
                                                 deps2);
                            });
                        (void)Internal::return_scratch_after(scratch, done);
                        return done;
                    }

                private:
                    /// @brief Where the bound operands hold the input.
                    OperandBinding in_;

                    /// @brief Where the bound operands hold the result.
                    OperandBinding out_;

                    /// @brief The element count of the input.
                    int64_t size_;

                    /// @brief Lends the staged partials at submit; none under ForceReference.
                    std::optional<ScratchLender> lender_;

                    /// @brief The partials the fold stages, as a function of the device's Profile.
                    PlannedPartials partials_;

                    /// @brief The reduction's two paths.
                    Dispatcher dispatch_;
            };
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
