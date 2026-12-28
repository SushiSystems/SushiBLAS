/**************************************************************************/
/* broadcast_part.hpp                                                     */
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
 * @file broadcast_part.hpp
 * @brief Declares BroadcastPartBody and make_broadcast_split, the split of a broadcast task over its outer index.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>

#include <SushiBLAS/functor_map/broadcast_task.hpp>
#include <SushiBLAS/functor_map/map_operand.hpp>
#include <SushiBLAS/functor_map/map_part.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @brief Holds what a part of a broadcast reads beside its operands: the functor, the
             *        extent of the inner index and the index that selects from each vector.
             * @tparam Op Carried, as K_MAP_OP_IS_CARRIED says.
             */
            template<typename Op, std::size_t N>
            struct BroadcastPartArgs
            {
                Op op;                                   /**< The functor. */
                std::uint64_t inner;                     /**< The extent of the inner index. */
                std::array<BroadcastIndex, N> selected_by; /**< The index that selects from each vector. */
            };

            /**
             * @brief Runs one part of a broadcast: the launch arm a whole run of the task submits,
             *        over the part's outer indices. Operand 0 is the output, 1 the matrix, then the vectors.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t N>
            struct BroadcastPartBody
            {
                using Args = BroadcastPartArgs<Op, N>;          /**< The functor and the geometry. */
                static constexpr std::size_t K_OPERANDS = N + 2; /**< The output, the matrix, the vectors. */

                /** @brief Submits outer indices [begin, begin + count) after deps and returns the event unwaited. */
                static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part,
                                       std::size_t begin, std::size_t count,
                                       const SushiRuntime::BoundOperands& table,
                                       const std::vector<sycl::event>& deps)
                {
                    BroadcastBinding<N> binding{begin + count, MapOperand(part.operands[0]),
                                                MapOperand(part.operands[1]), {},
                                                static_cast<std::size_t>(part.args.inner),
                                                part.args.selected_by};
                    for (std::size_t k = 0; k < N; ++k)
                        binding.vectors[k] = MapOperand(part.operands[k + 2]);
                    const BroadcastOperands<N> operands = outer_range(
                        binding.resolve(table), begin, count, Core::bytes_per_element(part.dtype));
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        with_element_type<Dom>(part.dtype, "Broadcast part", "broadcast part",
                                               LaunchBroadcastArm<Op, N>{h,
                                                                         Device::profile_for(queue),
                                                                         part.args.op, operands});
                    });
                }
            };

            /** @brief Returns where a broadcast operand lies, as strided_outer_split_of names it. */
            [[nodiscard]] inline Launch::SlicePlace slice_place(const MapOperand& operand,
                                                                std::size_t slice_elements, bool reused) noexcept
            {
                return Launch::SlicePlace{static_cast<std::uint32_t>(operand.binding.slot),
                                          static_cast<std::uint64_t>(operand.binding.byte_offset),
                                          static_cast<std::uint64_t>(slice_elements), reused};
            }

            /**
             * @brief Returns the split of a broadcast task through strided_outer_split_of, with the
             *        kernel a part runs, or nothing when the functor or the operands do not fit a split.
             * @param operation The broadcast's operation; the split names it joined with its kernel.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t N>
            [[nodiscard]] std::optional<StatedSplit>
            make_broadcast_split(SushiRuntime::OperationID operation, Core::DataType dtype,
                                 const BroadcastBinding<N>& binding, const Op& op)
            {
                if constexpr (!K_MAP_OP_IS_CARRIED<Op>)
                    return std::nullopt;
                else
                {
                    using Body = BroadcastPartBody<Dom, Op, N>;
                    OperandPart<typename Body::Args, Body::K_OPERANDS> part{
                        dtype, {}, typename Body::Args{op, static_cast<std::uint64_t>(binding.inner), binding.selected_by}};
                    part.operands[0] = binding.out.binding;
                    part.operands[1] = binding.a.binding;
                    std::array<Launch::SlicePlace, N + 1> ins{};
                    ins[0] = slice_place(binding.a, binding.inner, false);
                    for (std::size_t k = 0; k < N; ++k)
                    {
                        const bool reused = binding.selected_by[k] == BroadcastIndex::Inner;
                        part.operands[k + 2] = binding.vectors[k].binding;
                        ins[k + 1] = slice_place(binding.vectors[k], reused ? binding.inner : 1, reused);
                    }
                    return make_operand_split<Body>(operation, Launch::strided_outer_split_of(
                        static_cast<std::uint64_t>(binding.outer), Core::bytes_per_element(dtype),
                        slice_place(binding.out, binding.inner, false), ins), part);
                }
            }

            /**
             * @brief Builds the task body of a broadcast-shaped seam over operands found through its
             *        bound table, and states on description the split its parts run.
             * @param description Names the operation; its split is set when the broadcast fits one.
             * @param op The seam's functor after Detail::declare_functor.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t N>
            [[nodiscard]] inline BroadcastTask<Dom, Op, N> make_operand_broadcast_task(
                TaskDescription& description, Core::DataType dtype, const char* family,
                const char* name, const BroadcastBinding<N>& binding, const Op& op)
            {
                const std::optional<StatedSplit> split =
                    make_broadcast_split<Dom>(description.operation, dtype, binding, op);
                if (split)
                    description.state_split(*split);
                return BroadcastTask<Dom, Op, N>(dtype, family, name, binding, op);
            }
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
