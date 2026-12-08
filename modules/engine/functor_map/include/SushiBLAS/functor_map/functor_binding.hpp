/**************************************************************************/
/* functor_binding.hpp                                                    */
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
 * @file functor_binding.hpp
 * @brief Declares declare_functor(), which declares and binds every tensor a functor bundle names
 *        and returns the bound op its task holds.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <type_traits>

#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>

#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/functor_map/update_binding.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        namespace Detail
        {
            /** @brief Names the bindings of a kind a functor declares none of. */
            using NoBindings = std::array<OperandBinding, 0>;

            /** @brief Binds nothing, because a bare functor declares no reads. */
            template<typename Op>
            [[nodiscard]] inline NoBindings declare_reads(const Op&, OperandSet&, const char*) noexcept
            {
                return NoBindings{};
            }

            /** @brief Declares and binds a read bundle's reads; see ReadBound::declare_into. */
            template<typename Fn, typename... Reads>
            [[nodiscard]] inline std::array<OperandBinding, sizeof...(Reads)>
            declare_reads(const ReadBound<Fn, Reads...>& bound, OperandSet& operands,
                          const char* name)
            {
                return bound.declare_into(operands, name);
            }

            /** @brief Declares and binds the reads of the functor an update bundle wraps. */
            template<typename Inner, typename... Updates>
            [[nodiscard]] inline auto declare_reads(const UpdateBound<Inner, Updates...>& bound,
                                                    OperandSet& operands, const char* name)
            {
                return declare_reads(bound.inner(), operands, name);
            }

            /** @brief Declares and binds the reads of the functor a write bundle wraps. */
            template<typename Inner, typename... Writes>
            [[nodiscard]] inline auto declare_reads(const WriteBound<Inner, Writes...>& bound,
                                                    OperandSet& operands, const char* name)
            {
                return declare_reads(bound.inner(), operands, name);
            }

            /** @brief Binds nothing, because a functor without an update bundle declares no updates. */
            template<typename Op>
            [[nodiscard]] inline NoBindings declare_updates(const Op&, OperandSet&,
                                                            const char*) noexcept
            {
                return NoBindings{};
            }

            /** @brief Declares and binds an update bundle's updates; see UpdateBound::declare_into. */
            template<typename Inner, typename... Updates>
            [[nodiscard]] inline std::array<OperandBinding, sizeof...(Updates)>
            declare_updates(const UpdateBound<Inner, Updates...>& bound, OperandSet& operands,
                            const char* name)
            {
                return bound.declare_into(operands, name);
            }

            /** @brief Declares and binds the updates of the functor a write bundle wraps. */
            template<typename Inner, typename... Writes>
            [[nodiscard]] inline auto declare_updates(const WriteBound<Inner, Writes...>& bound,
                                                      OperandSet& operands, const char* name)
            {
                return declare_updates(bound.inner(), operands, name);
            }

            /** @brief Binds nothing, because a functor without a write bundle declares no writes. */
            template<typename Op>
            [[nodiscard]] inline NoBindings declare_writes(const Op&, OperandSet&,
                                                           const char*) noexcept
            {
                return NoBindings{};
            }

            /** @brief Declares and binds a write bundle's writes; see WriteBound::declare_into. */
            template<typename Inner, typename... Writes>
            [[nodiscard]] inline std::array<OperandBinding, sizeof...(Writes)>
            declare_writes(const WriteBound<Inner, Writes...>& bound, OperandSet& operands,
                           const char* name)
            {
                return bound.declare_into(operands, name);
            }

            /** @brief Returns make(op) for a functor that declares no reads and no updates. */
            template<typename Op, typename Make>
            [[nodiscard]] inline auto bound_around(const Op& op, const Make& make,
                                                   const NoBindings&, const NoBindings&)
            {
                return make(op);
            }

            /** @brief Returns the read bindings around make(fn), so the reads come first in the call. */
            template<typename Fn, typename... Reads, typename Make>
            [[nodiscard]] inline auto bound_around(
                const ReadBound<Fn, Reads...>& bound, const Make& make,
                const std::array<OperandBinding, sizeof...(Reads)>& reads, const NoBindings&)
            {
                return bound.bound_around(make(bound.functor()), reads);
            }

            /** @brief Returns the update bindings around make(fn), inside the reads of the functor it wraps. */
            template<typename Inner, typename... Updates, typename Make, typename Reads>
            [[nodiscard]] inline auto bound_around(
                const UpdateBound<Inner, Updates...>& bound, const Make& make, const Reads& reads,
                const std::array<OperandBinding, sizeof...(Updates)>& updates)
            {
                const auto wrap_updates = [&make, &updates](const auto& fn)
                {
                    using Made = std::decay_t<decltype(make(fn))>;
                    return WriteBoundOp<Made, Updates...>(make(fn), updates);
                };
                return bound_around(bound.inner(), wrap_updates, reads, NoBindings{});
            }

            /** @brief Returns a functor that declares nothing unchanged. */
            template<typename Op>
            [[nodiscard]] inline Op bound_functor(const Op& op, const NoBindings&, const NoBindings&,
                                                  const NoBindings&)
            {
                return op;
            }

            /** @brief Returns a read bundle's functor with its read bindings. */
            template<typename Fn, typename... Reads>
            [[nodiscard]] inline ReadBoundOp<Fn, Reads...> bound_functor(
                const ReadBound<Fn, Reads...>& bound,
                const std::array<OperandBinding, sizeof...(Reads)>& reads, const NoBindings&,
                const NoBindings&)
            {
                return bound.bound_around(bound.functor(), reads);
            }

            /** @brief Returns an update bundle's functor with its read and update bindings. */
            template<typename Inner, typename... Updates, typename Reads>
            [[nodiscard]] inline auto bound_functor(
                const UpdateBound<Inner, Updates...>& bound, const Reads& reads,
                const std::array<OperandBinding, sizeof...(Updates)>& updates, const NoBindings&)
            {
                return bound_around(bound, [](const auto& fn) { return fn; }, reads, updates);
            }

            /** @brief Returns a write bundle's functor with its read, update and write bindings. */
            template<typename Inner, typename... Writes, typename Reads, typename Updates>
            [[nodiscard]] inline auto bound_functor(
                const WriteBound<Inner, Writes...>& bound, const Reads& reads,
                const Updates& updates, const std::array<OperandBinding, sizeof...(Writes)>& writes)
            {
                const auto wrap_writes = [&writes](const auto& fn)
                {
                    return WriteBoundOp<std::decay_t<decltype(fn)>, Writes...>(fn, writes);
                };
                return bound_around(bound.inner(), wrap_writes, reads, updates);
            }

            /**
             * @brief Declares and binds the reads, the updates, then the writes op names.
             * @param op A bare functor, or a bind_scalars, bind_reads, bind_updates or bind_writes bundle.
             * @return op unchanged when it declares nothing, else the bound op the task holds.
             * @throws std::invalid_argument as each bundle's declare_into states.
             * @see modules/engine/functor_map/README.md
             */
            template<typename Op>
            [[nodiscard]] inline auto declare_functor(const Op& op, OperandSet& operands,
                                                      const char* name)
            {
                const auto reads = declare_reads(op, operands, name);
                const auto updates = declare_updates(op, operands, name);
                const auto writes = declare_writes(op, operands, name);
                return bound_functor(op, reads, updates, writes);
            }
        } // namespace Detail
    } // namespace Dispatch
} // namespace SushiBLAS
