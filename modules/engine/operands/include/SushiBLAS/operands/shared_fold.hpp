/**************************************************************************/
/* shared_fold.hpp                                                        */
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
 * @file shared_fold.hpp
 * @brief Declares state_shared_fold, which binds the leaf slots of a reduction and states its shared fold.
 * @author Mustafa Garip
 */


#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <tuple>
#include <type_traits>
#include <utility>

#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/scratch_pool.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/reduction/leaf_fold.hpp>

#include <SushiBLAS/operands/leaf_fold_part.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /** @brief Holds false: Dispatcher states no shared fold. */
            template<typename Dispatcher, typename T, typename W, typename Out, std::size_t N, typename = void>
            struct has_leaf_split : std::false_type
            {

            };

            /** @brief Holds true: Dispatcher has `leaf_split<T, W, Out>(operation, size, where)` for N inputs. */
            template<typename Dispatcher, typename T, typename W, typename Out, std::size_t N>
            struct has_leaf_split<Dispatcher, T, W, Out, N, std::void_t<
                decltype(std::declval<const Dispatcher&>().template leaf_split<T, W, Out>(
                    std::declval<SushiRuntime::OperationID>(), std::size_t{},
                    std::declval<const LeafFoldBindings<N>&>()))>>
                : std::true_type
            {

            };

            /** @brief Holds false: Dispatcher states no shared fold over inputs of their own type and map. */
            template<typename Dispatcher, typename W, typename Out, typename Where, typename = void>
            struct has_typed_leaf_split : std::false_type
            {

            };

            /** @brief Holds true: Dispatcher has `leaf_split<W, Out>(operation, size, where)` for a LeafFoldInputs. */
            template<typename Dispatcher, typename W, typename Out, typename Where>
            struct has_typed_leaf_split<Dispatcher, W, Out, Where, std::void_t<
                decltype(std::declval<const Dispatcher&>().template leaf_split<W, Out>(
                    std::declval<SushiRuntime::OperationID>(), std::size_t{}, std::declval<const Where&>()))>>
                : std::true_type
            {

            };

            /**
             * @brief Binds a buffer of leaf_count(size) slots of W to operands and states on
             *        description the split make_split returns for the term count and the slots, when
             *        the recorder states splits and the task is not ForceReference; otherwise changes nothing.
             * @param make_split Callable `(std::size_t n, const OperandBinding& slots) -> std::optional<StatedSplit>`.
             * @return Whether the split was stated.
             */
            template<typename W, typename MakeSplit>
            bool state_fold_with_slots(TaskRecorder& recorder, TaskDescription& description, OperandSet& operands,
                                       std::int64_t size, const MakeSplit& make_split)
            {
                if (size <= 0 || !recorder.can_state_fold_split() || recorder.mode() == ExecutionMode::ForceReference)
                    return false;
                const std::size_t n = static_cast<std::size_t>(size);

                // A planned split stays stated when the runtime runs the node whole: the slots then go unused.
                OperandSet shared = operands;
                const OperandBinding slots =
                    shared.bind_owned(recorder.node_buffers().allocate(Reduce::leaf_count(n) * sizeof(W)));
                const std::optional<StatedSplit> split = make_split(n, slots);
                if (!split)
                    return false;
                description.state_split(*split);
                operands = std::move(shared);
                return true;
            }
        } // namespace Detail

        /**
         * @brief Binds a buffer of leaf_count(size) slots of W to operands and states the shared
         *        fold's split over the inputs in on description, when the recorder states splits,
         *        the task is not ForceReference and dispatch has a shared fold; otherwise changes nothing.
         * @param size The term count.
         * @return Whether the split was stated.
         * @see modules/engine/operands/README.md
         */
        template<typename T, typename W, typename Out, typename Dispatcher, std::size_t N>
        bool state_shared_fold(TaskRecorder& recorder, TaskDescription& description, OperandSet& operands,
                               const Dispatcher& dispatch, std::int64_t size,
                               const std::array<LeafFoldInput, N>& in, const OperandBinding& out)
        {
            if constexpr (!Detail::has_leaf_split<Dispatcher, T, W, Out, N>::value)
                return false;
            else
                return Detail::state_fold_with_slots<W>(recorder, description, operands, size,
                    [&](std::size_t n, const OperandBinding& slots)
                    {
                        return dispatch.template leaf_split<T, W, Out>(description.operation, n,
                                                                       LeafFoldBindings<N>{in, slots, out});
                    });
        }

        /**
         * @brief Binds leaf_count(size) slots of W and states the shared fold over inputs of their
         *        own element type and map, as the overload over N inputs of one type does.
         * @tparam Inputs BandFoldInput, WholeFoldInput or a type with the same members.
         * @return Whether the split was stated.
         * @see modules/engine/operands/README.md
         */
        template<typename W, typename Out, typename Dispatcher, typename... Inputs>
        bool state_shared_fold(TaskRecorder& recorder, TaskDescription& description, OperandSet& operands,
                               const Dispatcher& dispatch, std::int64_t size, const std::tuple<Inputs...>& in,
                               const OperandBinding& out)
        {
            if constexpr (!Detail::has_typed_leaf_split<Dispatcher, W, Out, LeafFoldInputs<Inputs...>>::value)
                return false;
            else
                return Detail::state_fold_with_slots<W>(recorder, description, operands, size,
                    [&](std::size_t n, const OperandBinding& slots)
                    {
                        return dispatch.template leaf_split<W, Out>(description.operation, n,
                                                                    LeafFoldInputs<Inputs...>{in, slots, out});
                    });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
