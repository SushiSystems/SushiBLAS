/**************************************************************************/
/* leaf_fold_bindings.hpp                                                 */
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
 * @file leaf_fold_bindings.hpp
 * @brief Declares where the inputs, the leaf slots and the result of a shared fold sit among the bound operands, and the kinds of input.
 * @author Mustafa Garip
 */


#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <tuple>

#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>
#include <SushiBLAS/reduction/leaf_fold_split.hpp>
#include <SushiBLAS/reduction/leaf_term_reads.hpp>

namespace SushiBLAS
{
    namespace Dispatch
    {
        /**
         * @struct LeafFoldInput
         * @brief Holds where one input of a shared fold sits among the bound operands and the
         *        elements between two of its reads.
         */
        struct LeafFoldInput
        {
            OperandBinding at;          /**< The input's first element read. */
            std::int64_t increment = 1; /**< Elements from one read to the next; a split needs it above zero. */
        };

        /**
         * @struct LeafFoldBindings
         * @brief Holds where a shared fold's N inputs, leaf slots and result sit among the bound operands.
         */
        template<std::size_t N>
        struct LeafFoldBindings
        {
            std::array<LeafFoldInput, N> in; /**< The inputs, in the order the term reads them. */
            OperandBinding slots;            /**< The buffer of one slot per leaf, slot 0 at byte 0. */
            OperandBinding out;              /**< The one-element result. */
        };

        namespace Detail
        {
            /// @brief Bits of the slot of each operand a shared fold carries.
            inline constexpr unsigned K_LEAF_PART_SLOT_BITS = 8;

            /// @brief Bits of a byte offset, an increment, a length and the term count a shared fold carries.
            inline constexpr unsigned K_LEAF_PART_WIDE_BITS = 48;

            /** @brief Appends the slot, the byte offset and the increment of input. */
            inline void put_leaf_input(PartParameterWriter& writer, const LeafFoldInput& input)
            {
                writer.put(input.at.slot, K_LEAF_PART_SLOT_BITS)
                    .put(input.at.byte_offset, K_LEAF_PART_WIDE_BITS)
                    .put(static_cast<std::uint64_t>(input.increment), K_LEAF_PART_WIDE_BITS);
            }

            /** @brief Reads the slot, the byte offset and the increment of an input. */
            [[nodiscard]] inline LeafFoldInput take_leaf_input(PartParameterReader& reader)
            {
                LeafFoldInput input;
                input.at.slot = static_cast<std::size_t>(reader.take(K_LEAF_PART_SLOT_BITS));
                input.at.byte_offset = static_cast<std::size_t>(reader.take(K_LEAF_PART_WIDE_BITS));
                input.increment = static_cast<std::int64_t>(reader.take(K_LEAF_PART_WIDE_BITS));
                return input;
            }

            /** @brief Returns whether input is bound and its increment is above zero. */
            [[nodiscard]] inline bool leaf_input_splits(const LeafFoldInput& input) noexcept
            {
                return input.at.slot != OperandBinding::K_ABSENT && input.increment > 0;
            }

            /** @brief Returns the read of input through table. */
            template<typename E>
            [[nodiscard]] Reduce::StridedRead<E> leaf_input_read(const SushiRuntime::BoundOperands& table,
                                                                 const LeafFoldInput& input)
            {
                return Reduce::StridedRead<E>{operand_address<const E>(table, input.at), input.increment};
            }
        } // namespace Detail

        /**
         * @struct BandFoldInput
         * @brief Holds an input of elements of E that a shared fold reads as a band of its leaves.
         * @see modules/engine/operands/README.md
         */
        template<typename E>
        struct BandFoldInput
        {
            using Element = E; /**< The type of one element. */

            LeafFoldInput read; /**< Where the input sits and its increment. */

            /** @brief Returns whether the input is bound and its increment is above zero. */
            [[nodiscard]] bool splits() const noexcept { return Detail::leaf_input_splits(read); }

            /** @brief Returns the split's view of the input, whose element gives terms_per_element terms. */
            [[nodiscard]] Reduce::LeafInput split_input(std::uint64_t terms_per_element) const noexcept
            {
                return Reduce::LeafInput{static_cast<std::uint32_t>(read.at.slot),
                                         static_cast<std::uint64_t>(read.at.byte_offset), sizeof(E),
                                         static_cast<std::uint64_t>(read.increment), terms_per_element};
            }

            /** @brief Appends what a part needs of the input. */
            void put(PartParameterWriter& writer) const { Detail::put_leaf_input(writer, read); }

            /** @brief Reads back what put appended. */
            [[nodiscard]] static BandFoldInput take(PartParameterReader& reader)
            {
                return BandFoldInput{Detail::take_leaf_input(reader)};
            }

            /** @brief Returns the read of the input through table. */
            [[nodiscard]] Reduce::StridedRead<E> reader(const SushiRuntime::BoundOperands& table) const
            {
                return Detail::leaf_input_read<E>(table, read);
            }
        };

        /**
         * @struct WholeFoldInput
         * @brief Holds an input of elements of E that every part of a shared fold reads whole,
         *        because the elements a part reads of it depend on data.
         * @see modules/engine/operands/README.md
         */
        template<typename E>
        struct WholeFoldInput
        {
            using Element = E; /**< The type of one element. */

            LeafFoldInput read;         /**< Where the input sits and its increment. */
            std::uint64_t elements = 0; /**< The elements of the input, read at its increment. */

            /** @brief Returns whether the input is bound, has elements and its increment is above zero. */
            [[nodiscard]] bool splits() const noexcept { return elements > 0 && Detail::leaf_input_splits(read); }

            /** @brief Returns the split's view of the input: every byte up to its last element. */
            [[nodiscard]] Reduce::LeafWholeInput split_input(std::uint64_t) const noexcept
            {
                const std::uint64_t span = ((elements - 1) * static_cast<std::uint64_t>(read.increment) + 1) * sizeof(E);
                return Reduce::LeafWholeInput{static_cast<std::uint32_t>(read.at.slot),
                                              static_cast<std::uint64_t>(read.at.byte_offset) + span};
            }

            /** @brief Appends what a part needs of the input. */
            void put(PartParameterWriter& writer) const { Detail::put_leaf_input(writer, read); }

            /** @brief Reads back what put appended; the element count stays with the split. */
            [[nodiscard]] static WholeFoldInput take(PartParameterReader& reader)
            {
                return WholeFoldInput{Detail::take_leaf_input(reader), 0};
            }

            /** @brief Returns the read of the input through table. */
            [[nodiscard]] Reduce::StridedRead<E> reader(const SushiRuntime::BoundOperands& table) const
            {
                return Detail::leaf_input_read<E>(table, read);
            }
        };

        /**
         * @struct LeafFoldInputs
         * @brief Holds where the inputs of a shared fold, each of its own element type and map, its
         *        leaf slots and its result sit among the bound operands.
         * @tparam Inputs BandFoldInput, WholeFoldInput or a type with the same members.
         * @see modules/engine/operands/README.md
         */
        template<typename... Inputs>
        struct LeafFoldInputs
        {
            std::tuple<Inputs...> in; /**< The inputs, in the order the term reads them. */
            OperandBinding slots;     /**< The buffer of one slot per leaf, slot 0 at byte 0. */
            OperandBinding out;       /**< The one-element result. */
        };

    } // namespace Dispatch
} // namespace SushiBLAS
