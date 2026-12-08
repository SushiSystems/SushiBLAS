/**************************************************************************/
/* window_part.hpp                                                        */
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
 * @file window_part.hpp
 * @brief Declares how a window operation packs its part and states its split through window_split_of.
 * @author Mustafa Garip
 * @see modules/operations/spatial/README.md
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <sycl/sycl.hpp>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/spatial/window_part_parameters.hpp>
#include <SushiBLAS/spatial_kernels/pixel_index.hpp>
#include <SushiBLAS/spatial_kernels/window_split.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Returns where an operand laid out like span's input lies, by batch entry.
         * @see modules/operations/spatial/README.md
         */
        [[nodiscard]] inline Kernels::BatchPlace input_entries(const Spatial::WindowSpan& span,
                                                               const OperandBinding& binding,
                                                               std::uint64_t element_bytes) noexcept
        {
            return Kernels::BatchPlace{static_cast<std::uint32_t>(binding.slot),
                                       static_cast<std::uint64_t>(binding.byte_offset), element_bytes,
                                       span.in_batch_stride,
                                       Kernels::image_entry_elements(span.in_h, span.in_w, span.channels,
                                                                     Kernels::Indexing::input_strides(span))};
        }

        /**
         * @brief Returns where an operand laid out like span's output lies, by batch entry.
         * @see modules/operations/spatial/README.md
         */
        [[nodiscard]] inline Kernels::BatchPlace output_entries(const Spatial::WindowSpan& span,
                                                                const OperandBinding& binding,
                                                                std::uint64_t element_bytes) noexcept
        {
            return Kernels::BatchPlace{static_cast<std::uint32_t>(binding.slot),
                                       static_cast<std::uint64_t>(binding.byte_offset), element_bytes,
                                       span.out_batch_stride,
                                       Kernels::image_entry_elements(span.out_h, span.out_w, span.channels,
                                                                     Kernels::Indexing::output_strides(span))};
        }

        /**
         * @brief Runs one part of a window operation: the brick's launch over the part's batch
         *        entries, the code a whole run calls with every entry.
         * @tparam Kind Names Shape, K_OPERANDS, split_shape and run.
         * @see modules/operations/spatial/README.md
         */
        template<typename T, typename Kind>
        struct WindowPartBody
        {
            static constexpr std::size_t K_OPERANDS = Kind::K_OPERANDS;  /**< The kind's operands. */
            using Args = WindowArgs<Kind::Shape::K_FIELDS>;               /**< The span and the kind's fields. */

            /** @brief Submits batch entries [begin, begin + count) after deps and returns the event unwaited. */
            static sycl::event run(sycl::queue& queue, const OperandPart<Args, K_OPERANDS>& part,
                                   std::size_t begin, std::size_t count,
                                   const SushiRuntime::BoundOperands& table,
                                   const std::vector<sycl::event>& deps)
            {
                const Spatial::WindowSpan span = Detail::window_span_from(part.args.span);
                const typename Kind::Shape shape = Kind::Shape::from(Detail::widen_fields(part.args.shape));
                return Kind::template run<T>(queue, span, shape, part.operands, table,
                                             Kernels::BatchRange{static_cast<int64_t>(begin),
                                                                 static_cast<int64_t>(count)},
                                             deps);
            }
        };

        /**
         * @brief Returns whether a window operation states a split: its operands are reachable
         *        from the host and it has a batch entry.
         * @see modules/operations/spatial/README.md
         */
        [[nodiscard]] constexpr bool window_states_split(bool has_device_only_operand,
                                                         const Spatial::WindowSpan& span) noexcept
        {
            return !has_device_only_operand && span.batch > 0;
        }

        /**
         * @brief States on description the split of a window operation along its batch entries,
         *        when it states one and its part fits a split's parameters.
         * @tparam Kind Names Shape, K_OPERANDS, split_shape and run.
         * @param bindings The kind's operands, in its order.
         * @see modules/operations/spatial/README.md
         */
        template<typename Kind>
        void state_window_split(TaskDescription& description, const OperandSet& operands,
                                Core::DataType dtype, const Spatial::WindowSpan& span,
                                const typename Kind::Shape& shape,
                                const std::array<OperandBinding, Kind::K_OPERANDS>& bindings)
        {
            require_domain<Domain::Real>(dtype, "Spatial operation", description.name);
            if (!window_states_split(operands.has_device_only_operand(), span))
                return;
            const auto args = window_args(span, shape);
            if (!args)
                return;
            with_element_type<Domain::Real>(
                dtype, "Spatial operation", description.name,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    using Body = WindowPartBody<T, Kind>;
                    const OperandPart<typename Body::Args, Kind::K_OPERANDS> part{dtype, bindings, *args};
                    const std::optional<StatedSplit> split = make_operand_split<Body>(
                        description.operation,
                        Kernels::window_split_of(Kind::split_shape(span, shape, bindings, sizeof(T))), part);
                    if (split)
                        description.state_split(*split);
                });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
