/**************************************************************************/
/* element_operand_traits.hpp                                             */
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
 * @file element_operand_traits.hpp
 * @brief Declares ElementOperandTraits, what the GEMM kernels assume of an operand read by element.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Describes an access brick read by element through
         *        `T at(const T*, int64_t, int64_t) const`, never by vector or fragment.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename Access>
        struct ElementOperandTraits
        {
            /** @brief Whether 128-bit loads from an origin and offsets may read whole blocks. */
            static constexpr bool K_VECTOR_FETCH = false;

            /** @brief Whether the matrix units may load fragments of the operand. */
            static constexpr bool K_MATRIX_FRAGMENTS = false;

            /** @brief Whether the access computes where each run of adjacent elements lies. */
            static constexpr bool K_GATHERED = false;

            /** @brief Where the fast FLOAT32 tile finds runs of adjacent elements. */
            static constexpr OperandRuns K_RUNS = OperandRuns::None;

            /** @brief Returns whether neighbouring columns of op(X) are neighbouring elements. */
            [[nodiscard]] static constexpr bool rows_contiguous(const Access&) noexcept
            {
                return false;
            }

            /** @brief Returns whether neighbouring rows of op(X) are neighbouring elements. */
            [[nodiscard]] static constexpr bool columns_contiguous(const Access&) noexcept
            {
                return false;
            }

            /** @brief Returns 0: a brick read through at() has no leading dimension. */
            [[nodiscard]] static constexpr int64_t lead(const Access&) noexcept
            {
                return 0;
            }

            /** @brief Returns whether every offset inside a rows x cols block fits in 32 bits. */
            [[nodiscard]] static constexpr bool block_fits_int32(const Access&, int, int) noexcept
            {
                return false;
            }

            /** @brief Returns false: the matrix units load no operand read through at(). */
            [[nodiscard]] static constexpr bool matrix_fragments_fit(const Access&,
                                                                     int64_t) noexcept
            {
                return false;
            }

            /** @brief Returns whether whole tiles of the operand can be staged by 128-bit loads. */
            template<typename T>
            [[nodiscard]] static bool stages_by_vector(const T*, const Access&, int64_t) noexcept
            {
                return false;
            }

            /** @brief Returns 1: an operand read through at() is staged an element a load. */
            template<typename T>
            [[nodiscard]] static int vector_stage_width(const T*, const Access&, int64_t,
                                                        int64_t) noexcept
            {
                return 1;
            }

            /**
             * @brief Returns element (row0 + r, col0 + c) of a block inside the matrix, by at().
             * @pre The whole block lies inside the matrix.
             */
            template<typename T>
            [[nodiscard]] static T load_interior(const T* p, int64_t row0, int64_t col0, int r,
                                                 int c, const Access& s, bool) noexcept
            {
                return s.at(p, row0 + r, col0 + c);
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
