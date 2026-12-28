/**************************************************************************/
/* zip_part.hpp                                                           */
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
 * @file zip_part.hpp
 * @brief Declares the split an in-place zip task states through strided_zip_split_of and the kernel one part runs.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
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
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/launch_1d.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>

#include <SushiBLAS/functor_map/map_operand.hpp>
#include <SushiBLAS/functor_map/map_part.hpp>
#include <SushiBLAS/functor_map/map_task.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /**
             * @brief Runs one part of an in-place zip: zip_inplace over the part's elements,
             *        through the launch arm a whole run of the task submits.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t N>
            struct ZipPartBody
            {
                using Args = Op;                          /**< The functor rides as the arguments. */
                static constexpr std::size_t K_OPERANDS = N; /**< Every operand, in functor order. */

                /** @brief Submits elements [begin, begin + count) after deps and returns the event unwaited. */
                static sycl::event run(sycl::queue& queue, const OperandPart<Op, N>& part,
                                       std::size_t begin, std::size_t count,
                                       const SushiRuntime::BoundOperands& table,
                                       const std::vector<sycl::event>& deps)
                {
                    const std::size_t first = begin * Core::bytes_per_element(part.dtype);
                    std::array<void*, N> ptrs{};
                    bool vec_ok = true;
                    for (std::size_t k = 0; k < N; ++k)
                    {
                        ptrs[k] = operand_address<std::byte>(table, part.operands[k]) + first;
                        vec_ok = vec_ok && Launch::is_vector_aligned(ptrs[k]);
                    }
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        with_element_type<Dom>(part.dtype, "Zip part", "zip part",
                                               LaunchZipArm<Op, N>{h, Device::profile_for(queue),
                                                                   part.args, count, vec_ok, ptrs});
                    });
                }
            };

            /**
             * @brief Returns the split of an in-place zip through strided_zip_split_of, with the
             *        kernel a part runs, or nothing when the functor or the operands do not fit.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t N>
            [[nodiscard]] std::optional<StatedSplit>
            make_zip_split(SushiRuntime::OperationID operation, Core::DataType dtype, std::size_t n,
                           const std::array<MapOperand, N>& operands, const Op& op)
            {
                if constexpr (!K_MAP_OP_IS_CARRIED<Op>)
                    return std::nullopt;
                else
                {
                    OperandPart<Op, N> part{dtype, {}, op};
                    std::array<Launch::ElementPlace, N> places{};
                    for (std::size_t k = 0; k < N; ++k)
                    {
                        part.operands[k] = operands[k].binding;
                        places[k] = element_place(operands[k].binding);
                    }
                    return make_operand_split<ZipPartBody<Dom, Op, N>>(operation, Launch::strided_zip_split_of(
                        static_cast<std::uint64_t>(n), Core::bytes_per_element(dtype), places), part);
                }
            }

            /**
             * @brief Builds the task body of an in-place zip over operands found through its bound
             *        table, and states on description the split its parts run.
             * @param description Names the operation; its split is set when the zip fits one.
             * @see modules/engine/functor_map/README.md
             */
            template<Domain Dom, typename Op, std::size_t N>
            [[nodiscard]] inline ZipTask<Dom, Op, N> make_operand_zip_task(
                TaskDescription& description, Core::DataType dtype, const char* family,
                const char* name, std::size_t n, const std::array<MapOperand, N>& operands, const Op& op)
            {
                const std::optional<StatedSplit> split =
                    make_zip_split<Dom>(description.operation, dtype, n, operands, op);
                if (split)
                    description.state_split(*split);
                return ZipTask<Dom, Op, N>(dtype, family, name, n, operands, op);
            }
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
