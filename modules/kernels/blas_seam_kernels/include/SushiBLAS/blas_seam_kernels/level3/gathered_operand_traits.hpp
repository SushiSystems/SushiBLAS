/**************************************************************************/
/* gathered_operand_traits.hpp                                            */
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
 * @file gathered_operand_traits.hpp
 * @brief Declares GatheredOperandTraits, for an operand whose runs lie at computed offsets.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/blas_seam_kernels/level3/element_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Describes an access brick that computes where each run of adjacent elements
         *        lies; a brick's GemmOperandTraits derives from it.
         * @tparam Access Has `at`, `transposed()`, `int64_t offset(row, col)`, negative for a zero
         *         stored nowhere, and `bool holds_whole_runs(int64_t width)`: whether each aligned
         *         block of `width` elements is one run, aligned in the storage as well.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename Access, OperandRuns Runs>
        struct GatheredOperandTraits : ElementOperandTraits<Access>
        {
            static_assert(Runs == OperandRuns::AlongRows || Runs == OperandRuns::AlongColumns,
                          "a gathered operand holds its runs along one named axis");

            /** @brief Where the fast FLOAT32 tile finds runs of adjacent elements. */
            static constexpr OperandRuns K_RUNS = Runs;

            /** @brief Whether a matrix-unit policy that gathers may load fragments. */
            static constexpr bool K_MATRIX_FRAGMENTS = true;

            /** @brief Whether the access computes where each run of adjacent elements lies. */
            static constexpr bool K_GATHERED = true;

            /** @brief Returns whether the runs lie in the rows of op(X). */
            [[nodiscard]] static constexpr bool rows_contiguous(const Access&) noexcept
            {
                return Runs == OperandRuns::AlongRows;
            }

            /** @brief Returns whether the runs lie in the columns of op(X). */
            [[nodiscard]] static constexpr bool columns_contiguous(const Access&) noexcept
            {
                return Runs == OperandRuns::AlongColumns;
            }

            /**
             * @brief Returns whether every 16-byte load of HALF elements reads one aligned run.
             * @param stride_batch Elements between the operands of two batch entries.
             */
            [[nodiscard]] static constexpr bool matrix_fragments_fit(const Access& access,
                                                                     int64_t stride_batch) noexcept
            {
                constexpr int64_t K_LOAD = GemmJointMatrixTile::K_LEAD_MULTIPLE;
                return access.holds_whole_runs(K_LOAD) && stride_batch % K_LOAD == 0;
            }

            /**
             * @brief Returns the elements one staging load of the fast FLOAT32 kernel reads: 4
             *        where the runs are whole and aligned and divide @p extent, else 1.
             * @param extent Elements of op(X) along the axis of the runs.
             */
            template<typename T>
            [[nodiscard]] static int vector_stage_width(const T* p, const Access& access,
                                                        int64_t stride_batch,
                                                        int64_t extent) noexcept
            {
                const bool aligned =
                    reinterpret_cast<std::uintptr_t>(p) % (4 * sizeof(T)) == std::uintptr_t{0};
                return aligned && access.holds_whole_runs(4) && stride_batch % 4 == 0 &&
                               extent % 4 == 0
                           ? 4
                           : 1;
            }
        };
    } // namespace Kernels
} // namespace SushiBLAS
