/**************************************************************************/
/* chunk_subtraction.hpp                                                  */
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
 * @file chunk_subtraction.hpp
 * @brief Declares subtract_chunk, which takes a solved chunk off a row below it.
 * @author Mustafa Garip
 * @see modules/kernels/blas_kernels/README.md
 */

#pragma once

#include <cstdint>
#include <utility>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Subtracts steps @p from + U, every read issued before the first use. */
                template<typename Wide, typename Update, std::int32_t... U>
                SUSHIBLAS_ALWAYS_INLINE void subtract_batch(
                    Wide& sum, const StagedRow<Wide>& row, std::int32_t solved,
                    const Update& update, std::int32_t from,
                    std::integer_sequence<std::int32_t, U...>)
                {
                    const std::uint32_t steps = row.batch(from);
                    const Wide terms[] = {row.term(from + U, ((steps >> U) & 1U) != 0U)...};
                    const StagedRow<Wide> values{row.local, solved, row.steps};
                    const Wide known[] = {values.term(from + U, ((steps >> U) & 1U) != 0U)...};
                    ((((steps >> U) & 1U) != 0U ? update.subtract(sum, terms[U], known[U])
                                                : void()),
                     ...);
                }
            } // namespace Detail

            /**
             * @brief Returns @p sum less the row's terms of a solved chunk, in step order.
             * @param solved The offset, in the row's local memory, of the value of step 0.
             * @param width Steps of the chunk; row.steps holds none from it on.
             */
            template<typename Wide, typename Update>
            [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide subtract_chunk(const StagedRow<Wide>& row,
                                                                      std::int32_t solved,
                                                                      std::int32_t width,
                                                                      const Update& update,
                                                                      Wide sum)
            {
                for (std::int32_t from = 0; from < width; from += K_CHUNK_TERMS)
                    Detail::subtract_batch(
                        sum, row, solved, update, from,
                        std::make_integer_sequence<std::int32_t, K_CHUNK_TERMS>{});
                return sum;
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
