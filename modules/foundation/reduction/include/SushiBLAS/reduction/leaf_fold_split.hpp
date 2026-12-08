/**************************************************************************/
/* leaf_fold_split.hpp                                                    */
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
 * @file leaf_fold_split.hpp
 * @brief Declares leaf_fold_split_of and its inputs, the split of a shared fold as data: its leaves, the bytes each part reads and the slots it writes.
 * @author Mustafa Garip
 */


#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include <SushiRuntime/machine/band_map.hpp>
#include <SushiRuntime/machine/bounded_band_map.hpp>
#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/machine/operand_map.hpp>
#include <SushiRuntime/machine/whole_map.hpp>

#include <SushiBLAS/reduction/leaf_fold.hpp>

namespace SushiBLAS
{
    namespace Reduce
    {
        /**
         * @struct LeafInput
         * @brief Holds where the input of a shared fold lies: its position among the bound
         *        operands, its first byte, its element size and the elements between two terms.
         */
        struct LeafInput
        {
            std::uint32_t operand = 0;       /**< Position among the operands the task bound. */
            std::uint64_t byte_offset = 0;   /**< Bytes from the allocation's base to term 0. */
            std::uint64_t element_bytes = 0; /**< Bytes of one element. */
            std::uint64_t increment = 1;     /**< Elements from one element read to the next; above zero. */
            std::uint64_t terms_per_element = 1; /**< Terms one element gives; divides K_FOLD_LEAF. */

            /** @brief Returns the band of its leaves a part reads of the input over n terms, cut at its last byte. */
            [[nodiscard]] SushiRuntime::OperandMap read_of(std::uint64_t n) const
            {
                const std::uint64_t leaf_elements = K_FOLD_LEAF / terms_per_element;
                const std::uint64_t elements = n / terms_per_element;
                const std::uint64_t leaf_stride = leaf_elements * increment * element_bytes;
                const std::uint64_t end = byte_offset + ((elements - 1) * increment + 1) * element_bytes;
                return SushiRuntime::OperandMap{operand, {SushiRuntime::BoundedBandMap{byte_offset, leaf_stride, end}}};
            }

            /** @brief Returns the bytes one leaf reads of the input. */
            [[nodiscard]] std::uint64_t leaf_bytes() const noexcept
            {
                return (K_FOLD_LEAF / terms_per_element) * element_bytes;
            }

            /** @brief Returns the bytes every part reads of the input beside its leaves: none. */
            [[nodiscard]] std::uint64_t part_bytes() const noexcept
            {
                return 0;
            }
        };

        /**
         * @struct LeafWholeInput
         * @brief Holds an input of a shared fold that every part reads whole: its position among
         *        the bound operands and the bytes from its allocation's base to its last byte.
         */
        struct LeafWholeInput
        {
            std::uint32_t operand = 0; /**< Position among the operands the task bound. */
            std::uint64_t bytes = 0;   /**< Bytes from the allocation's base to the input's last byte. */

            /** @brief Returns the whole map every part reads of the input, whatever n. */
            [[nodiscard]] SushiRuntime::OperandMap read_of(std::uint64_t) const
            {
                return SushiRuntime::OperandMap{operand, {SushiRuntime::WholeMap{bytes}}};
            }

            /** @brief Returns the bytes one leaf reads of the input beside the whole: none. */
            [[nodiscard]] std::uint64_t leaf_bytes() const noexcept
            {
                return 0;
            }

            /** @brief Returns the bytes every part reads of the input: all of them. */
            [[nodiscard]] std::uint64_t part_bytes() const noexcept
            {
                return bytes;
            }
        };

        namespace Detail
        {
            /** @brief Returns the split of a shared fold over n terms with no input yet: leaves, grain 1, a slot per leaf, a fold join. */
            [[nodiscard]] inline SushiRuntime::NodeSplit leaf_fold_split_frame(std::uint64_t n, std::uint32_t slots,
                                                                                std::uint64_t slot_bytes)
            {
                SushiRuntime::NodeSplit split;
                split.axis = 0;
                split.extent = leaf_count(n);
                split.grain = 1;
                split.writes.push_back(SushiRuntime::OperandMap{slots, {SushiRuntime::BandMap{0, slot_bytes}}});
                split.cost.operations.linear = K_FOLD_LEAF;
                split.cost.bytes.linear = slot_bytes;
                split.join.kind = SushiRuntime::JoinKind::Fold;
                return split;
            }

            /**
             * @brief Adds one input to split: its read map, its bytes per leaf and its bytes per part.
             * @tparam Input LeafInput, LeafWholeInput or a type with the same three members.
             */
            template<typename Input>
            void add_leaf_input(SushiRuntime::NodeSplit& split, std::uint64_t n, const Input& input)
            {
                split.reads.push_back(input.read_of(n));
                split.cost.bytes.linear += input.leaf_bytes();
                split.cost.bytes.fixed += input.part_bytes();
            }
        } // namespace Detail

        /**
         * @brief Returns the split of a shared fold over n terms: leaves, grain 1, a band per input, a slot per leaf, a fold join.
         * @param slots Position of the slot buffer among the bound operands; slot 0 at byte 0.
         * @return The split with no operation, parameters or fold named; the caller names them.
         * @pre n > 0 and a multiple of each terms_per_element; slot_bytes is the accumulation type's size.
         * @see modules/foundation/reduction/README.md
         */
        template<std::size_t N>
        [[nodiscard]] SushiRuntime::NodeSplit leaf_fold_split_of(std::uint64_t n,
                                                                 const std::array<LeafInput, N>& inputs,
                                                                 std::uint32_t slots, std::uint64_t slot_bytes)
        {
            SushiRuntime::NodeSplit split = Detail::leaf_fold_split_frame(n, slots, slot_bytes);
            for (const LeafInput& in : inputs)
                Detail::add_leaf_input(split, n, in);
            return split;
        }

        /**
         * @brief Returns the split of a shared fold over n terms whose inputs each name their own
         *        map: a band of its leaves (LeafInput) or the whole input (LeafWholeInput).
         * @param slots Position of the slot buffer among the bound operands; slot 0 at byte 0.
         * @return The split with no operation, parameters or fold named; the caller names them.
         * @pre n > 0 and a multiple of each band's terms_per_element; slot_bytes is the accumulation type's size.
         * @see modules/foundation/reduction/README.md
         */
        template<typename... Inputs>
        [[nodiscard]] SushiRuntime::NodeSplit leaf_fold_split_of(std::uint64_t n, const std::tuple<Inputs...>& inputs,
                                                                 std::uint32_t slots, std::uint64_t slot_bytes)
        {
            SushiRuntime::NodeSplit split = Detail::leaf_fold_split_frame(n, slots, slot_bytes);
            std::apply([&](const Inputs&... in) { (Detail::add_leaf_input(split, n, in), ...); }, inputs);
            return split;
        }
    } // namespace Reduce
} // namespace SushiBLAS
