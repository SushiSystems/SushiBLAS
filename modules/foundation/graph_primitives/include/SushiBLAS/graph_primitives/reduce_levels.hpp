/**************************************************************************/
/* reduce_levels.hpp                                                      */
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
 * @file reduce_levels.hpp
 * @brief Declares the scratch, the operands and the empty case both forms of reduce() record.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <utility>
#include <vector>

#include <SushiRuntime/api/data/buffer.hpp>
#include <SushiRuntime/api/graph/access.hpp>
#include <SushiRuntime/api/graph/node_options.hpp>
#include <SushiRuntime/api/vocabulary/dependencies.hpp>
#include <SushiRuntime/core/error.hpp>
#include <SushiRuntime/core/result.hpp>

#include <SushiBLAS/graph_primitives/element_window.hpp>
#include <SushiBLAS/graph_primitives/fixed_order_reduce.hpp>
#include <SushiBLAS/graph_primitives/invalid_graph.hpp>
#include <SushiBLAS/graph_primitives/reduce_close.hpp>
#include <SushiBLAS/graph_primitives/scratch_region.hpp>

namespace SushiBLAS
{
    namespace GraphPrimitives
    {
        namespace Detail
        {
            /** @brief Holds the block the partials of a reduction lie in, with its windows. */
            template <typename T>
            struct ReduceScratch
            {
                T* data = nullptr;       /**< First partial; null when one level folds all. */
                ScratchRegion<T> region; /**< Windows of the block; empty without a block. */
            };

            /** @brief Holds what the node of one level reads, writes and declares. */
            template <typename T>
            struct ReduceLevelOperands
            {
                const T* source = nullptr;   /**< First value the level folds. */
                T* destination = nullptr;    /**< First partial it produces. */
                SushiRuntime::Reads reads;   /**< The values, then the regions a caller adds. */
                SushiRuntime::Writes writes; /**< The partials. */
            };

            /**
             * @brief Takes the scratch the partials of levels lie in, on the device of input.
             * @return The block with its windows, neither for a single level, or the recorder's
             *         error.
             */
            template <class Port, class Input>
            [[nodiscard]] SushiRuntime::Result<ReduceScratch<BufferValue<Input>>>
            take_reduce_scratch(Port& recorder, const Input& input,
                                const std::vector<ReduceLevel>& levels)
            {
                using T = BufferValue<Input>;
                const std::size_t count = reduce_scratch_count(levels);
                if (count == 0)
                    return ReduceScratch<T>();

                const SushiRuntime::DeviceIndex device = input.device_index().value();
                auto block = recorder.template scratch<T>(count, device, input.residency());
                if (!block)
                    return SushiRuntime::make_error(std::move(block.error()));
                auto named = name_scratch(recorder, *block, count, device);
                if (!named)
                    return SushiRuntime::make_error(std::move(named.error()));
                return ReduceScratch<T>{*block, *named};
            }

            /**
             * @brief Returns the operands of the level at index: the first reads the input, the
             *        last writes the output, and every other partial lies in the scratch.
             * @param also_read Regions the node reads beside its values.
             */
            template <class InputSpan, class OutputSpan, typename T, class... Regions>
            [[nodiscard]] ReduceLevelOperands<T>
            reduce_level_operands(const std::vector<ReduceLevel>& levels, std::size_t index,
                                  const InputSpan& input, const OutputSpan& output,
                                  const ReduceScratch<T>& scratch, const Regions&... also_read)
            {
                using SushiRuntime::Reads;
                using SushiRuntime::Writes;

                const ReduceLevel& level = levels[index];
                const bool first = index == 0;
                const bool last = index + 1 == levels.size();
                return ReduceLevelOperands<T>{
                    first ? input.data() : scratch.data + level.in_offset,
                    last ? output.data() : scratch.data + level.out_offset,
                    first ? access_of<Reads>(input, also_read...)
                          : Reads(scratch.region.window(level.in_offset, level.in_count),
                                  also_read...),
                    last ? access_of<Writes>(output)
                         : Writes(scratch.region.window(level.out_offset, level.out_count))};
            }

            /**
             * @brief Records the node that writes identity as the result of folding no value, so a
             *        reader of the output orders after it.
             * @return Nothing, or the recorder's refusal.
             */
            template <class Port, class OutputSpan, typename T>
            [[nodiscard]] SushiRuntime::Result<void>
            record_identity(Port& recorder, const OutputSpan& output, T identity,
                            const SushiRuntime::NodeOptions& node)
            {
                T* const out = output.data();
                recorder.kernel(std::size_t{1},
                    SushiRuntime::Access(SushiRuntime::Reads(),
                                         access_of<SushiRuntime::Writes>(output)),
                    [out, identity](std::size_t)
                    {
                        store_identity(out, identity);
                    },
                    node);
                return recording_outcome(recorder);
            }
        } // namespace Detail
    } // namespace GraphPrimitives
} // namespace SushiBLAS
