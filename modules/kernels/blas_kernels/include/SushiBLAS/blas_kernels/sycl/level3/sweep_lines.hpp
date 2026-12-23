/**************************************************************************/
/* sweep_lines.hpp                                                        */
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
 * @file sweep_lines.hpp
 * @brief Declares SweepLines, which loads a square of a triangle's terms along its stored axis.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
 */

#pragma once

#include <algorithm>
#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/off_diagonal_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Holds which terms of a square of the triangle one lane loads. */
                struct SweepSquare
                {
                    int64_t row = 0;        /**< Solve position of the square's first row. */
                    int64_t column = 0;     /**< Solve position of its first column. */
                    std::int32_t lane = 0;  /**< The lane's place along a stored line. */
                    std::int32_t first = 0; /**< The first line the lane loads. */
                    std::int32_t last = 0;  /**< One past the last line the lane loads. */
                };

                /**
                 * @brief Loads the terms below the diagonal of a square of a triangle, a stored
                 *        line a load and a lane an element of it, K_LOADS loads in flight.
                 *
                 * Rows and columns are counted in solve order. A line is a column of op(A) where
                 * its rows are adjacent in storage, else a row.
                 * @see docs/design/PUBLIC_SEAM/SOLVE_SWEEPS.md
                 */
                template<typename T, typename Brick>
                class SweepLines
                {
                    public:
                        /** @brief Names the type a term is held in. */
                        using Wide = Accumulator<T>;

                        /** @brief Holds the lines an item loads before it stores any of them. */
                        static constexpr std::int32_t K_LOADS = sizeof(Wide) > 8 ? 16 : 32;

                        /** @brief Binds the triangle whose terms are loaded. */
                        explicit SweepLines(const TriangleOperand<T, Brick>& triangle) noexcept
                            : line_is_row_(triangle.brick.contiguous_rows()),
                              across_(line_is_row_ ? Below::of(triangle.brick).transposed()
                                                   : Below::of(triangle.brick)),
                              order_(triangle.order), reach_(triangle.reach),
                              forward_(triangle.forward)
                        {

                        }

                        /** @brief Returns whether a stored line is a row of op(A). */
                        [[nodiscard]] bool line_is_row() const noexcept
                        {
                            return line_is_row_;
                        }

                        /**
                         * @brief Narrows @p square to the lines whose element of its lane lies
                         *        below the diagonal, inside the band and inside the triangle.
                         */
                        [[nodiscard]] SweepSquare stored(SweepSquare square) const noexcept
                        {
                            const int64_t fixed =
                                (line_is_row_ ? square.column : square.row) + square.lane;
                            const int64_t origin = line_is_row_ ? square.row : square.column;
                            const int64_t low = line_is_row_ ? fixed + 1 : fixed - reach_;
                            const int64_t high =
                                line_is_row_ ? std::min(fixed + reach_ + 1, order_)
                                             : (fixed < order_ ? fixed : origin);
                            const int64_t first = square.first;
                            const int64_t last = square.last;
                            square.first =
                                static_cast<std::int32_t>(std::clamp(low - origin, first, last));
                            square.last =
                                static_cast<std::int32_t>(std::clamp(high - origin, first, last));
                            return square;
                        }

                        /**
                         * @brief Loads lines [from, from + K_LOADS) of the lane into @p terms and
                         *        sets the entries at or past square.last to zero.
                         * @pre @p square is one stored() gave, and from >= square.first.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void load(Wide (&terms)[K_LOADS], const T* A,
                                                          const SweepSquare& square,
                                                          std::int32_t from) const noexcept
                        {
                            const int64_t fixed =
                                step((line_is_row_ ? square.column : square.row) + square.lane);
                            const int64_t start =
                                step((line_is_row_ ? square.row : square.column) + from);
                            const std::int32_t count = square.last - from;
                            auto cursor = across_.cursor(fixed, start);
                            #pragma unroll
                            for (std::int32_t n = 0; n < K_LOADS; ++n)
                            {
                                const int64_t line = forward_ ? start + n : start - n;
                                // An entry left unset would hold its register from launch to exit.
                                terms[n] = n < count ? Wide(across_.at(A, fixed, line, cursor))
                                                     : Wide(0);
                                if (forward_)
                                    across_.advance(cursor, fixed, line);
                                else
                                    across_.retreat(cursor, fixed, line);
                            }
                        }

                    private:
                        /** @brief Names the brick of the terms, which all lie below the diagonal. */
                        using Below = OffDiagonalBrick<Brick>;

                        /** @brief Returns the step solved at position @p p of the solve order. */
                        [[nodiscard]] int64_t step(int64_t p) const noexcept
                        {
                            return forward_ ? p : order_ - 1 - p;
                        }

                        /// @brief Whether a stored line is a row of op(A).
                        bool line_is_row_;

                        /// @brief The brick whose rows cross the stored lines.
                        typename Below::Type across_;

                        /// @brief Steps of the triangle.
                        int64_t order_;

                        /// @brief Later steps one solved step is subtracted from, at most.
                        int64_t reach_;

                        /// @brief Whether step s needs the steps below it.
                        bool forward_;
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
