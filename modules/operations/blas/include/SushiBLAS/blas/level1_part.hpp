/**************************************************************************/
/* level1_part.hpp                                                        */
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
 * @file level1_part.hpp
 * @brief Declares what a part of a Level 1 map carries and state_strided_split, which states its
 *        split through the strided map and zip splits of launch.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>

#include <SushiRuntime/handle/bound_operands.hpp>
#include <SushiRuntime/machine/node_split.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/operand_part.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/launch/strided_map_split.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @brief Names an operand of a Level 1 map: where its task bound it and the elements
         *        between two of its elements.
         */
        struct StridedOperand
        {
            OperandBinding binding; /**< Where the task's bound table holds the operand. */
            std::int64_t increment; /**< The operand's BLAS increment. */
        };

        /**
         * @brief Holds what a Level 1 part reads beside its operands: each operand's increment
         *        and the operation's own scalars.
         * @tparam Scalars Trivially copyable.
         */
        template<typename Scalars, std::size_t N>
        struct StridedArgs
        {
            std::array<std::int64_t, N> increments; /**< Each operand's increment, in operand order. */
            Scalars scalars;                        /**< The operation's scalars. */
        };

        /** @brief Holds no scalar, for an operation that has none. */
        struct NoScalars
        {
        };

        /** @brief Holds the alpha of axpy and scal. */
        template<typename T>
        struct AlphaScalar
        {
            T alpha; /**< The factor. */
        };

        namespace Detail
        {
            /**
             * @brief Returns the address of element begin of operand k of part, for a part whose
             *        operands step by a positive increment.
             */
            template<typename T, typename Args, std::size_t N>
            [[nodiscard]] T* strided_element(const OperandPart<Args, N>& part, std::size_t k, std::size_t begin,
                                             const SushiRuntime::BoundOperands& table)
            {
                return operand_address<T>(table, part.operands[k]) +
                       static_cast<std::int64_t>(begin) * part.args.increments[k];
            }
        } // namespace Detail

        /**
         * @brief Returns whether a Level 1 map states a split: its operands are reachable from the
         *        host, it has elements, and every increment is above zero, which a band needs.
         * @see modules/operations/blas/README.md
         */
        template<std::size_t N>
        [[nodiscard]] bool strided_states_split(bool has_device_only_operand, std::int64_t n,
                                                const std::array<StridedOperand, N>& operands) noexcept
        {
            if (has_device_only_operand || n <= 0)
                return false;
            for (const StridedOperand& operand : operands)
                if (operand.increment <= 0)
                    return false;
            return true;
        }

        /**
         * @brief States on description the split of a Level 1 map when it states one, for the
         *        element type dtype names.
         * @throws std::invalid_argument when Dom does not admit dtype, before anything is stated.
         * @tparam Part A template whose Part<T> names Args (a StridedArgs), K_OPERANDS, split_of and run.
         * @param scalars_of Returns Part<T>'s scalars from the element type's tag.
         * @see modules/operations/blas/README.md
         */
        template<template<typename> class Part, Domain Dom = Domain::RealAndComplex, std::size_t N,
                 typename ScalarsOf>
        void state_strided_split(TaskDescription& description, const OperandSet& operands,
                                 Core::DataType dtype, std::int64_t n,
                                 const std::array<StridedOperand, N>& strided, ScalarsOf&& scalars_of)
        {
            require_domain<Dom>(dtype, "BLAS operation", description.name);
            if (!strided_states_split(operands.has_device_only_operand(), n, strided))
                return;
            with_element_type<Dom>(
                dtype, "BLAS operation", description.name,
                [&](auto tag)
                {
                    using T = typename decltype(tag)::type;
                    using Body = Part<T>;
                    static_assert(Body::K_OPERANDS == N, "A Level 1 part names each operand once.");
                    OperandPart<typename Body::Args, N> part{};
                    part.dtype = dtype;
                    part.args.scalars = scalars_of(tag);
                    std::array<Launch::ElementPlace, N> places{};
                    for (std::size_t k = 0; k < N; ++k)
                    {
                        part.operands[k] = strided[k].binding;
                        part.args.increments[k] = strided[k].increment;
                        places[k] = Launch::ElementPlace{static_cast<std::uint32_t>(strided[k].binding.slot),
                                                         static_cast<std::uint64_t>(strided[k].binding.byte_offset),
                                                         strided[k].increment};
                    }
                    const std::optional<StatedSplit> split = make_operand_split<Body>(
                        description.operation, Body::split_of(static_cast<std::uint64_t>(n), places), part);
                    if (split)
                        description.state_split(*split);
                });
        }
    } // namespace Dispatch
} // namespace SushiBLAS
