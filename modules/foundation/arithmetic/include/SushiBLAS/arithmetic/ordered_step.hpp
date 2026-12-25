/**************************************************************************/
/* ordered_step.hpp                                                       */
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
 * @file ordered_step.hpp
 * @brief Declares the step a device sum takes, whose order no compiler can change.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <cstring>
#include <type_traits>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace Detail
        {
            /** @brief Names the widest unsigned integer whose size divides the size of T. */
            template <typename T>
            using StepWord = std::conditional_t<
                sizeof(T) % sizeof(std::uint64_t) == 0, std::uint64_t,
                std::conditional_t<
                    sizeof(T) % sizeof(std::uint32_t) == 0, std::uint32_t,
                    std::conditional_t<sizeof(T) % sizeof(std::uint16_t) == 0, std::uint16_t,
                                       std::uint8_t>>>;

            /** @brief Holds whether the pass serves a GPU whose compiler keeps sums in order. */
#if defined(__SYCL_DEVICE_ONLY__) && (defined(__NVPTX__) || defined(__AMDGCN__))
            inline constexpr bool K_PASS_KEEPS_SUM_ORDER = true;
#else
            inline constexpr bool K_PASS_KEEPS_SUM_ORDER = false;
#endif
        } // namespace Detail

        /**
         * @brief Combines as Combine does, in an order no compiler can change.
         * @tparam Combine Binary functor; must be trivially copyable.
         * @see modules/foundation/arithmetic/README.md
         */
        template <class Combine>
        class OrderedStep final
        {
            public:
                /**
                 * @brief Wraps the combiner of one sum.
                 * @param op The combiner; the kernel captures the step by value.
                 */
                explicit OrderedStep(const Combine& op) : op_(op)
                {

                }

                /**
                 * @brief Returns op(accumulator, element), bit for bit.
                 * @tparam T Element type; must be trivially copyable.
                 */
                template <typename T>
                [[nodiscard]] T operator()(const T& accumulator, const T& element) const
                {
                    if constexpr (std::is_integral_v<T> || Detail::K_PASS_KEEPS_SUM_ORDER)
                        return op_(accumulator, element);
                    else
                        return pin<T>(op_(accumulator, element));
                }

            private:
                /** @brief Returns value after an exclusive or of its words with zero_. */
                template <typename T>
                [[nodiscard]] T pin(T value) const
                {
                    static_assert(std::is_trivially_copyable_v<T>,
                                  "A device sum copies its values as bytes.");
                    using Word = Detail::StepWord<T>;
                    Word words[sizeof(T) / sizeof(Word)];
                    std::memcpy(words, &value, sizeof(T));
                    for (Word& word : words)
                        word = static_cast<Word>(word ^ zero_);
                    std::memcpy(&value, words, sizeof(T));
                    return value;
                }

                Combine op_;             /**< The combiner of the sum. */
                std::uint64_t zero_ = 0; /**< Zero, which a kernel's compiler cannot know. */
        };
    } // namespace Kernels
} // namespace SushiBLAS
