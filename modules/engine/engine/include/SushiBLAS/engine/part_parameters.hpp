/**************************************************************************/
/* part_parameters.hpp                                                    */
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
 * @file part_parameters.hpp
 * @brief Declares PartParameterWriter and PartParameterReader, the packing of a part's state into a split's parameters.
 * @author Mustafa Garip
 */

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <new>
#include <type_traits>
#include <vector>

#include <SushiRuntime/machine/node_split.hpp>
#include <SushiRuntime/core/span.hpp>

namespace SushiBLAS
{
    /// @brief The words a split carries beside its range: the runtime's K_MAX_SPLIT_PARAMETERS.
    inline constexpr std::size_t K_PART_PARAMETER_WORDS = SushiRuntime::K_MAX_SPLIT_PARAMETERS;

    /// @brief The bits a split carries beside its range.
    inline constexpr std::size_t K_PART_PARAMETER_BITS = K_PART_PARAMETER_WORDS * 64;

    /**
     * @brief Packs fields of stated widths into the words of a split's parameters, and remembers
     *        whether every field fitted.
     * @see modules/engine/engine/README.md
     */
    class PartParameterWriter final
    {
        public:
            /** @brief Appends value in bits bits; a value wider than bits or past the last word marks the pack unfit. */
            PartParameterWriter& put(std::uint64_t value, unsigned bits) noexcept
            {
                if (bits < 64 && (value >> bits) != 0)
                    fits_ = false;
                if (!fits_ || used_ + bits > K_PART_PARAMETER_BITS)
                {
                    fits_ = false;
                    return *this;
                }
                for (unsigned bit = 0; bit < bits; ++bit, ++used_)
                    if (((value >> bit) & 1u) != 0)
                        words_[used_ / 64] |= std::uint64_t{1} << (used_ % 64);
                return *this;
            }

            /** @brief Appends a signed value in bits bits; a negative value marks the pack unfit. */
            PartParameterWriter& put_count(std::int64_t value, unsigned bits) noexcept
            {
                if (value < 0)
                    fits_ = false;
                return put(static_cast<std::uint64_t>(value < 0 ? 0 : value), bits);
            }

            /**
             * @brief Appends the bytes of value.
             * @tparam T Trivially copyable; a pointer or a type that holds one is refused.
             */
            template<typename T>
            PartParameterWriter& put_bytes(const T& value) noexcept
            {
                static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>,
                              "A part parameter is the bytes of a trivially copyable value.");
                unsigned char bytes[sizeof(T)];
                std::memcpy(bytes, &value, sizeof(T));
                for (std::size_t i = 0; i < sizeof(T); ++i)
                    put(bytes[i], 8);
                return *this;
            }

            /** @brief Marks the pack unfit, for a value no field width can carry. */
            PartParameterWriter& refuse() noexcept
            {
                fits_ = false;
                return *this;
            }

            /** @brief Returns whether every field fitted. */
            [[nodiscard]] bool fits() const noexcept { return fits_; }

            /** @brief Returns the words in use, or none when a field did not fit. */
            [[nodiscard]] std::vector<std::uint64_t> words() const
            {
                if (!fits_)
                    return {};
                return std::vector<std::uint64_t>(words_.begin(), words_.begin() + (used_ + 63) / 64);
            }

        private:
            /// @brief The packed bits, least significant first.
            std::array<std::uint64_t, K_PART_PARAMETER_WORDS> words_{};

            /// @brief Bits written so far.
            std::size_t used_ = 0;

            /// @brief Whether every field so far fitted.
            bool fits_ = true;
    };

    /**
     * @brief Reads back, in the same order and widths, the fields a PartParameterWriter packed.
     * @see modules/engine/engine/README.md
     */
    class PartParameterReader final
    {
        public:
            /** @brief Reads the words a part was given. */
            explicit PartParameterReader(SushiRuntime::span<const std::uint64_t> words) noexcept
                : words_(words)
            {

            }

            /** @brief Returns the next field of bits bits; a bit past the words reads 0. */
            [[nodiscard]] std::uint64_t take(unsigned bits) noexcept
            {
                std::uint64_t value = 0;
                for (unsigned bit = 0; bit < bits; ++bit, ++used_)
                {
                    const std::size_t word = used_ / 64;
                    if (word < words_.size() && ((words_[word] >> (used_ % 64)) & 1u) != 0)
                        value |= std::uint64_t{1} << bit;
                }
                return value;
            }

            /** @brief Returns the next field of bits bits as a signed count. */
            [[nodiscard]] std::int64_t take_count(unsigned bits) noexcept
            {
                return static_cast<std::int64_t>(take(bits));
            }

            /**
             * @brief Returns the next sizeof(T) bytes as a T.
             * @tparam T Trivially copyable; it needs no default constructor.
             */
            template<typename T>
            [[nodiscard]] T take_bytes() noexcept
            {
                static_assert(std::is_trivially_copyable_v<T> && !std::is_pointer_v<T>,
                              "A part parameter is the bytes of a trivially copyable value.");
                unsigned char bytes[sizeof(T)];
                for (std::size_t i = 0; i < sizeof(T); ++i)
                    bytes[i] = static_cast<unsigned char>(take(8));
                // memcpy into the storage implicitly creates the T that launder then reaches.
                alignas(T) unsigned char storage[sizeof(T)];
                std::memcpy(storage, bytes, sizeof(T));
                return *std::launder(reinterpret_cast<const T*>(storage));
            }

        private:
            /// @brief The words the part was given.
            SushiRuntime::span<const std::uint64_t> words_;

            /// @brief Bits read so far.
            std::size_t used_ = 0;
    };
} // namespace SushiBLAS
