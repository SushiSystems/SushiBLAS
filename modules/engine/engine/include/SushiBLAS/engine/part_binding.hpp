/**************************************************************************/
/* part_binding.hpp                                                       */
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
 * @file part_binding.hpp
 * @brief Declares put_element_binding and take_element_binding, how a split's parameters carry where an operand sits.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>

#include <SushiBLAS/engine/operand_binding.hpp>
#include <SushiBLAS/engine/part_parameters.hpp>

namespace SushiBLAS
{
    /**
     * @brief Appends the slot of an operand in slot_bits and its offset in elements of T in
     *        offset_bits; an operand that starts between two elements marks the pack unfit.
     * @see modules/engine/engine/README.md
     */
    template<typename T>
    void put_element_binding(PartParameterWriter& writer, const OperandBinding& binding,
                             unsigned slot_bits, unsigned offset_bits)
    {
        if (binding.byte_offset % sizeof(T) != 0)
            writer.refuse();
        writer.put(binding.slot, slot_bits).put(binding.byte_offset / sizeof(T), offset_bits);
    }

    /**
     * @brief Reads the slot and the element offset put_element_binding appended.
     * @see modules/engine/engine/README.md
     */
    template<typename T>
    [[nodiscard]] OperandBinding take_element_binding(PartParameterReader& reader,
                                                      unsigned slot_bits, unsigned offset_bits)
    {
        OperandBinding binding;
        binding.slot = static_cast<std::size_t>(reader.take(slot_bits));
        binding.byte_offset = static_cast<std::size_t>(reader.take(offset_bits)) * sizeof(T);
        return binding;
    }
} // namespace SushiBLAS
