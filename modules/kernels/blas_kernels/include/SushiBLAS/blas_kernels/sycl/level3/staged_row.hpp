/**************************************************************************/
/* staged_row.hpp                                                         */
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
 * @file staged_row.hpp
 * @brief Declares StagedRow, one row's terms of a chunk of steps in local memory.
 * @author Mustafa Garip
 * @see modules/kernels/blas_kernels/README.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /** @brief Holds the most steps of a chunk, one a bit of StagedRow::steps. */
            inline constexpr std::int32_t K_CHUNK_WIDEST = 64;

            /** @brief Holds the terms a row reads from local memory before it uses any of them. */
            inline constexpr std::int32_t K_CHUNK_TERMS = 8;

            /**
             * @brief Returns the mask of steps [@p first, @p last) of a chunk, bit c for step c.
             * @pre 0 <= first and last <= K_CHUNK_WIDEST; last <= first gives no step.
             */
            [[nodiscard]] constexpr std::uint64_t chunk_steps(std::int32_t first,
                                                              std::int32_t last) noexcept
            {
                if (last <= first)
                    return 0U;
                return (~std::uint64_t{0} >> (K_CHUNK_WIDEST - (last - first))) << first;
            }

            /** @brief Holds the terms one row subtracts of the steps of a chunk or a window. */
            template<typename Wide>
            struct StagedRow
            {
                sycl::local_accessor<Wide, 1> local; /**< The local memory of the group. */
                std::int32_t terms = 0;              /**< The offset of the term of step 0. */
                std::uint64_t steps = 0;             /**< Bit c is set when step c has a term. */

                /** @brief Returns the row's terms of the @p width steps from step @p first on. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE StagedRow chunk(std::int32_t first,
                                                                      std::int32_t width) const
                {
                    return StagedRow{local, terms + first,
                                     (steps >> first) & chunk_steps(0, width)};
                }

                /** @brief Returns the bits of steps [@p from, @p from + K_CHUNK_TERMS). */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE std::uint32_t batch(
                    std::int32_t from) const noexcept
                {
                    return static_cast<std::uint32_t>(steps >> from) &
                           ((1U << K_CHUNK_TERMS) - 1U);
                }

                /** @brief Returns the term of step @p c when @p held, else zero. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide term(std::int32_t c, bool held) const
                {
                    return held ? Wide(local[terms + c]) : Wide(0);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
