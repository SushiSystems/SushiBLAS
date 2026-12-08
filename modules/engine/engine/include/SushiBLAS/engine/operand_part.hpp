/**************************************************************************/
/* operand_part.hpp                                                       */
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
 * @file operand_part.hpp
 * @brief Declares the part of a split over N bound operands: its parameters, the kernel shell a
 *        part runs and the StatedSplit that joins them.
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
#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_kernel.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>

namespace SushiBLAS
{
    /// @brief Bits of the slot of each operand an operand part carries.
    inline constexpr unsigned K_PART_SLOT_BITS = 8;

    /// @brief Bits of the byte offset of each operand an operand part carries.
    inline constexpr unsigned K_PART_OFFSET_BITS = 48;

    /// @brief Bits of the element type an operand part carries.
    inline constexpr unsigned K_PART_DTYPE_BITS = 8;

    /**
     * @brief Holds what one part of a split over N bound operands reads beside its range: the
     *        element type, where each operand sits and the arguments of its body.
     * @tparam Args Trivially copyable and holding no pointer.
     * @see modules/engine/engine/README.md
     */
    template<typename Args, std::size_t N>
    struct OperandPart
    {
        Core::DataType dtype;                    /**< The element type of every operand. */
        std::array<OperandBinding, N> operands;  /**< Where each operand sits, in the body's order. */
        Args args;                               /**< What the body reads beside the operands. */
    };

    /**
     * @brief Returns the parameters of part, or nothing when it does not fit them: an operand
     *        past slot 255 or 2^48 bytes, or arguments wider than the words left.
     * @see modules/engine/engine/README.md
     */
    template<typename Args, std::size_t N>
    [[nodiscard]] std::optional<std::vector<std::uint64_t>> operand_part_parameters(const OperandPart<Args, N>& part)
    {
        PartParameterWriter writer;
        writer.put(static_cast<std::uint64_t>(part.dtype), K_PART_DTYPE_BITS);
        for (const OperandBinding& operand : part.operands)
            writer.put(operand.slot, K_PART_SLOT_BITS).put(operand.byte_offset, K_PART_OFFSET_BITS);
        writer.put_bytes(part.args);
        if (!writer.fits())
            return std::nullopt;
        return writer.words();
    }

    /**
     * @brief Returns the part operand_part_parameters packed.
     * @pre parameters came from operand_part_parameters<Args, N>.
     */
    template<typename Args, std::size_t N>
    [[nodiscard]] OperandPart<Args, N> read_operand_part(SushiRuntime::span<const std::uint64_t> parameters)
    {
        PartParameterReader reader(parameters);
        const auto dtype = static_cast<Core::DataType>(reader.take(K_PART_DTYPE_BITS));
        std::array<OperandBinding, N> operands{};
        for (OperandBinding& operand : operands)
        {
            operand.slot = static_cast<std::size_t>(reader.take(K_PART_SLOT_BITS));
            operand.byte_offset = static_cast<std::size_t>(reader.take(K_PART_OFFSET_BITS));
        }
        return OperandPart<Args, N>{dtype, operands, reader.take_bytes<Args>()};
    }

    /**
     * @brief Runs one part of a split over bound operands: reads its parameters and hands the
     *        part's elements to Body.
     * @tparam Body Names Args and K_OPERANDS, and has a static run(queue, part, begin, count,
     *         table, dependencies) returning the part's event.
     * @see modules/engine/engine/README.md
     */
    template<typename Body>
    struct OperandPartKernel
    {
        /** @brief Submits the part after dependencies and returns its event unwaited. */
        static sycl::event run(const SushiRuntime::SplitPart& range,
                               SushiRuntime::span<const std::uint64_t> parameters,
                               sycl::queue& queue,
                               SushiRuntime::span<const sycl::event> dependencies,
                               SushiRuntime::BoundOperands table)
        {
            const OperandPart<typename Body::Args, Body::K_OPERANDS> part =
                read_operand_part<typename Body::Args, Body::K_OPERANDS>(parameters);
            return Body::run(queue, part, static_cast<std::size_t>(range.begin),
                             static_cast<std::size_t>(range.end - range.begin), table,
                             std::vector<sycl::event>(dependencies.begin(), dependencies.end()));
        }
    };

    /**
     * @brief Returns split with the operation and parameters of part and the kernel Body runs,
     *        or nothing when part does not fit a split's parameters.
     * @param operation The task's operation; the split names it joined with its kernel.
     * @param split The axis, maps, grain and cost the task's brick states.
     * @see modules/engine/engine/README.md
     */
    template<typename Body>
    [[nodiscard]] std::optional<StatedSplit>
    make_operand_split(SushiRuntime::OperationID operation, SushiRuntime::NodeSplit split,
                       const OperandPart<typename Body::Args, Body::K_OPERANDS>& part)
    {
        std::optional<std::vector<std::uint64_t>> parameters = operand_part_parameters(part);
        if (!parameters)
            return std::nullopt;
        using Kernel = OperandPartKernel<Body>;
        auto stated = std::make_shared<SushiRuntime::NodeSplit>(std::move(split));
        stated->operation = part_operation<Kernel>(operation);
        stated->parameters = std::move(*parameters);
        return StatedSplit{std::move(stated), &Kernel::run};
    }
} // namespace SushiBLAS
