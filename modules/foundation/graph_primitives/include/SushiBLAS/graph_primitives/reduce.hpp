/**************************************************************************/
/* reduce.hpp                                                             */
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
 * @file reduce.hpp
 * @brief Declares reduce(), a fixed-order reduction recorded through a Recorder.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include <SushiRuntime/api/data/buffer.hpp>
#include <SushiRuntime/api/graph/access.hpp>
#include <SushiRuntime/api/graph/device_sized.hpp>
#include <SushiRuntime/api/graph/node_options.hpp>
#include <SushiRuntime/api/vocabulary/dependencies.hpp>
#include <SushiRuntime/api/vocabulary/late_count.hpp>

#include <SushiBLAS/arithmetic/ordered_step.hpp>

#include <SushiBLAS/graph_primitives/argument_checks.hpp>
#include <SushiBLAS/graph_primitives/element_window.hpp>
#include <SushiBLAS/graph_primitives/fixed_order_reduce.hpp>
#include <SushiBLAS/graph_primitives/fixed_order_scan.hpp>
#include <SushiBLAS/graph_primitives/invalid_graph.hpp>
#include <SushiBLAS/graph_primitives/node_stamper.hpp>
#include <SushiBLAS/graph_primitives/primitive_options.hpp>
#include <SushiBLAS/graph_primitives/primitive_recorder.hpp>
#include <SushiBLAS/graph_primitives/reduce_close.hpp>
#include <SushiBLAS/graph_primitives/reduce_levels.hpp>
#include <SushiBLAS/graph_primitives/scratch_region.hpp>

namespace SushiBLAS
{
    namespace GraphPrimitives
    {
        /**
         * @brief Places the operands of reduce() inside their buffers, in elements.
         * @see modules/foundation/graph_primitives/README.md
         */
        struct ReduceWindow
        {
            std::size_t input_offset = 0;  /**< Element of input the fold starts at. */
            std::size_t output_offset = 0; /**< Element of output that receives the result. */
        };

        /**
         * @brief Records a reduction of n values whose combination order never varies.
         * @tparam Combine Binary functor; must be trivially copyable.
         * @param output Receives the result at window.output_offset; identity when n is zero.
         * @param options Names and classes every node; none leaves them unnamed and Unstated.
         * @return Nothing, InvalidGraph, AllocationFailed or the recorder's refusal.
         * @see modules/foundation/graph_primitives/README.md
         */
        template <class Port, class Input, class Output, class Combine,
                  std::enable_if_t<K_IS_PRIMITIVE_RECORDER<Port>, int> = 0>
        [[nodiscard]] SushiRuntime::Result<void>
        reduce(Port& recorder,
               const Input& input,
               const Output& output, std::size_t n, Combine op,
               Detail::BufferValue<Input> identity, ReduceWindow window = {},
               const std::optional<PrimitiveOptions>& options = std::nullopt)
        {
            using T = Detail::BufferValue<Input>;
            static_assert(Detail::K_IS_PORT_BUFFER<Port, Input> &&
                              Detail::K_IS_PORT_BUFFER<Port, Output>,
                          "The operands of reduce() must be the Buffer type of the port.");
            using SushiRuntime::Access;

            Detail::ReduceShape shape;
            shape.count = n;
            shape.input = Detail::operand_of(input, window.input_offset);
            shape.output = Detail::operand_of(output, window.output_offset);
            SushiRuntime::Result<void> checked = Detail::validate_reduce(shape, options);
            if (!checked)
                return checked;
            Detail::NodeStamper stamper(options, "graph.reduce");

            const auto in_span = Detail::elements(input, window.input_offset, n);
            const auto out_span =
                Detail::elements(output, window.output_offset, std::size_t{1});

            if (n == 0)
                return Detail::record_identity(recorder, out_span, identity,
                                               stamper.stage("level", std::size_t{1}));

            const std::vector<Detail::ReduceLevel> levels = Detail::plan_reduction(n);
            const auto scratch = Detail::take_reduce_scratch(recorder, input, levels);
            if (!scratch)
                return SushiRuntime::make_error(scratch.error());
            const Kernels::OrderedStep<Combine> step(op);

            // Every node this call records belongs to one rule.
            auto rule = recorder.rule();

            for (std::size_t i = 0; i < levels.size(); ++i)
            {
                const auto operands =
                    Detail::reduce_level_operands(levels, i, in_span, out_span, *scratch);
                const T* src = operands.source;
                T* dst = operands.destination;
                const std::size_t in_count = levels[i].in_count;

                recorder.kernel(levels[i].out_count, Access(operands.reads, operands.writes),
                    [src, dst, in_count, step](std::size_t t)
                    {
                        dst[t] = fold_indexed_tile(step, src, t, in_count);
                    },
                    stamper.stage("level", levels[i].out_count));
            }

            return Detail::recording_outcome(recorder);
        }

        /**
         * @brief Records a reduction whose live element count is resolved once per run.
         * @tparam Combine Binary functor; must be trivially copyable.
         * @param output Receives the result at window.output_offset; identity at live count 0.
         * @param options Names and classes every node; none leaves them unnamed and Unstated.
         * @return Nothing, or an error as the fixed-count overload returns, for n.capacity();
         *         a run returns an error if the live count exceeds n.capacity().
         */
        template <class Port, class Input, class Output, class Combine,
                  std::enable_if_t<K_IS_PRIMITIVE_RECORDER<Port>, int> = 0>
        [[nodiscard]] SushiRuntime::Result<void>
        reduce(Port& recorder,
               const Input& input,
               const Output& output, SushiRuntime::LateCount n,
               Combine op, Detail::BufferValue<Input> identity,
               ReduceWindow window = {},
               const std::optional<PrimitiveOptions>& options = std::nullopt)
        {
            using T = Detail::BufferValue<Input>;
            static_assert(Detail::K_IS_PORT_BUFFER<Port, Input> &&
                              Detail::K_IS_PORT_BUFFER<Port, Output>,
                          "The operands of reduce() must be the Buffer type of the port.");
            using SushiRuntime::Access;
            using SushiRuntime::DeviceSized;
            using SushiRuntime::LateCount;
            using SushiRuntime::Reads;
            using SushiRuntime::Writes;
            using SushiRuntime::BufferRegion;

            const std::size_t capacity = n.capacity();
            Detail::ReduceShape shape;
            shape.count = capacity;
            shape.input = Detail::operand_of(input, window.input_offset);
            shape.output = Detail::operand_of(output, window.output_offset);
            SushiRuntime::Result<void> checked = Detail::validate_reduce(shape, options);
            if (!checked)
                return checked;
            Detail::NodeStamper stamper(options, "graph.reduce");

            const auto in_span =
                Detail::elements(input, window.input_offset, capacity);
            const auto out_span =
                Detail::elements(output, window.output_offset, std::size_t{1});

            const std::vector<Detail::ReduceLevel> levels = Detail::plan_tiled_levels(capacity);
            // With capacity zero the identity is the answer on every run.
            if (levels.empty())
                return Detail::record_identity(recorder, out_span, identity,
                                               stamper.stage("close"));

            const auto scratch = Detail::take_reduce_scratch(recorder, input, levels);
            if (!scratch)
                return SushiRuntime::make_error(scratch.error());

            // state[i] is the live in_count of level i, state[level_count + i] its out_count.
            const std::size_t level_count = levels.size();
            auto state_block = recorder.template scratch<std::uint32_t>(
                2 * level_count, input.device_index().value(), input.residency());
            if (!state_block)
                return SushiRuntime::make_error(std::move(state_block.error()));
            std::uint32_t* state = *state_block;
            auto state_named = Detail::name_scratch(recorder, state, 2 * level_count,
                                                    input.device_index().value());
            if (!state_named)
                return SushiRuntime::make_error(std::move(state_named.error()));
            const BufferRegion state_region = state_named->whole();

            // Every node this call records belongs to one rule.
            auto rule = recorder.rule();

            recorder.resolve(std::array<LateCount, 1>{n}, input.device_index().value(),
                Access(Reads(), Writes(state_region)),
                [state, level_count](const std::array<std::size_t, 1>& live)
                {
                    Detail::fill_live_level_words(level_count, live[0], state);
                },
                stamper.stage("resolve", std::size_t{1}));

            const Kernels::OrderedStep<Combine> step(op);
            for (std::size_t i = 0; i < levels.size(); ++i)
            {
                const auto operands = Detail::reduce_level_operands(
                    levels, i, in_span, out_span, *scratch, state_region);
                const T* src = operands.source;
                T* dst = operands.destination;

                recorder.kernel(
                    DeviceSized{levels[i].out_count, state + level_count + i, state + i},
                    Access(operands.reads, operands.writes),
                    [src, dst, step](std::size_t t, std::size_t in_count)
                    {
                        dst[t] = fold_indexed_tile(step, src, t, in_count);
                    },
                    stamper.stage("level", levels[i].out_count));
            }

            // A live count of zero folds no level, so this node is the only writer of identity.
            T* const out_base = out_span.data();
            recorder.kernel(
                DeviceSized{std::size_t{1}, nullptr, state},
                Access(Reads(state_region), Detail::access_of<Writes>(out_span)),
                [out_base, identity](std::size_t, std::size_t live_n)
                {
                    Detail::close_empty_reduction(out_base, live_n, identity);
                },
                stamper.stage("close", std::size_t{1}));

            return Detail::recording_outcome(recorder);
        }

        /**
         * @brief Records a fixed-count reduction that takes identity from Combine::identity().
         * @tparam Combine Binary functor with a static identity(); must be trivially copyable.
         * @return As the overload that takes an identity.
         */
        template <class Port, class Input, class Output, class Combine,
                  std::enable_if_t<K_IS_PRIMITIVE_RECORDER<Port>, int> = 0>
        [[nodiscard]] SushiRuntime::Result<void>
        reduce(Port& recorder,
               const Input& input,
               const Output& output, std::size_t n, Combine op,
               ReduceWindow window = {},
               const std::optional<PrimitiveOptions>& options = std::nullopt)
        {
            return GraphPrimitives::reduce(recorder, input, output, n, op,
                                           Combine::identity(), window, options);
        }

        /**
         * @brief Records a late-bound reduction that takes identity from Combine::identity().
         * @tparam Combine Binary functor with a static identity(); must be trivially copyable.
         * @return As the overload that takes an identity.
         */
        template <class Port, class Input, class Output, class Combine,
                  std::enable_if_t<K_IS_PRIMITIVE_RECORDER<Port>, int> = 0>
        [[nodiscard]] SushiRuntime::Result<void>
        reduce(Port& recorder,
               const Input& input,
               const Output& output, SushiRuntime::LateCount n,
               Combine op, ReduceWindow window = {},
               const std::optional<PrimitiveOptions>& options = std::nullopt)
        {
            return GraphPrimitives::reduce(recorder, input, output, n, op,
                                           Combine::identity(), window, options);
        }

    } // namespace GraphPrimitives
} // namespace SushiBLAS
