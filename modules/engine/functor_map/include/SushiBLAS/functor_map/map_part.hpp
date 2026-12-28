/**************************************************************************/
/* map_part.hpp                                                           */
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
 * @file map_part.hpp
 * @brief Declares the split a map task states through strided_map_split_of and the body one part runs.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/core/operation_id.hpp>
#include <SushiRuntime/core/span.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/split_part.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>

#include <SushiBLAS/functor_map/map_operand.hpp>
#include <SushiBLAS/functor_map/map_task.hpp>
#include <SushiBLAS/functor_map/read_binding.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @brief Holds whether a map's functor rides in a split: trivially copyable and holding
             *        no binding of a declared read or write, whose bytes a part's maps do not name.
             */
            template<typename Op>
            inline constexpr bool K_MAP_OP_IS_CARRIED =
                !IsBoundOp<Op>::value && std::is_trivially_copyable_v<Op>;

            /** @brief Returns where a bound operand lies, as a strided map split names it. */
            [[nodiscard]] inline Launch::ElementPlace element_place(const OperandBinding& binding) noexcept
            {
                return Launch::ElementPlace{static_cast<std::uint32_t>(binding.slot),
                                            static_cast<std::uint64_t>(binding.byte_offset)};
            }

            /**
             * @brief Runs one part of a map: strided_map over the part's elements, through the
             *        launch arm a whole run of the task submits. Operand 0 is the output.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t Arity>
            struct MapPartBody
            {
                using Args = Op;                                      /**< The functor rides as the arguments. */
                static constexpr std::size_t K_OPERANDS = Arity + 1; /**< The output, then the inputs. */

                /** @brief Submits elements [begin, begin + count) after deps and returns the event unwaited. */
                static sycl::event run(sycl::queue& queue, const OperandPart<Op, K_OPERANDS>& part,
                                       std::size_t begin, std::size_t count,
                                       const SushiRuntime::BoundOperands& table,
                                       const std::vector<sycl::event>& deps)
                {
                    const std::size_t first = begin * Core::bytes_per_element(part.dtype);
                    void* const out = operand_address<std::byte>(table, part.operands[0]) + first;
                    std::array<const void*, Arity> in{};
                    for (std::size_t k = 0; k < Arity; ++k)
                        in[k] = operand_address<const std::byte>(table, part.operands[k + 1]) + first;
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        with_element_type<Dom>(part.dtype, "Map part", "map part",
                                               LaunchMapArm<Op, Arity>{h,
                                                                       Device::profile_for(queue),
                                                                       part.args, count, out, in});
                    });
                }
            };

            /**
             * @brief Returns the split of a map task through strided_map_split_of, with the kernel
             *        a part runs, or nothing when the functor or the operands do not fit a split.
             * @param operation The map's operation; the split names it joined with its kernel.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t Arity>
            [[nodiscard]] std::optional<StatedSplit>
            make_map_split(SushiRuntime::OperationID operation, Core::DataType dtype, std::size_t n,
                           const MapOperand& out, const std::array<MapOperand, Arity>& in, const Op& op)
            {
                if constexpr (!K_MAP_OP_IS_CARRIED<Op>)
                    return std::nullopt;
                else
                {
                    using Body = MapPartBody<Dom, Op, Arity>;
                    OperandPart<Op, Body::K_OPERANDS> part{dtype, {}, op};
                    part.operands[0] = out.binding;
                    std::array<Launch::ElementPlace, Arity> places{};
                    for (std::size_t k = 0; k < Arity; ++k)
                    {
                        part.operands[k + 1] = in[k].binding;
                        places[k] = element_place(in[k].binding);
                    }
                    return make_operand_split<Body>(operation, Launch::strided_map_split_of(
                        static_cast<std::uint64_t>(n), Core::bytes_per_element(dtype),
                        element_place(out.binding), places), part);
                }
            }

            /**
             * @brief Builds the task body of a map-shaped seam over operands found through its
             *        bound table, and states on description the split its parts run.
             * @param description Names the operation; its split is set when the map fits one.
             * @param op The seam's functor after Detail::declare_functor.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, typename... Ins>
            [[nodiscard]] inline MapTask<Dom, Op, sizeof...(Ins)> make_operand_map_task(
                TaskDescription& description, Core::DataType dtype, const char* family,
                const char* name, std::size_t n, const MapOperand& out, const Op& op, const Ins&... ins)
            {
                const std::array<MapOperand, sizeof...(Ins)> in{ins...};
                const std::optional<StatedSplit> split =
                    make_map_split<Dom>(description.operation, dtype, n, out, in, op);
                if (split)
                    description.state_split(*split);
                return MapTask<Dom, Op, sizeof...(Ins)>(dtype, family, name, n, out, in, op);
            }
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
