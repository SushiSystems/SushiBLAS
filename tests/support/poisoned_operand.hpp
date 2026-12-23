/**************************************************************************/
/* poisoned_operand.hpp                                                   */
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
 * @file poisoned_operand.hpp
 * @brief Declares PoisonedOperand, a GEMM operand whose storage past its extents holds a value no
 *        kernel may read into a tile.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Holds an operand read as (e, k), in either order, whose lines are padded to 8
         *        elements and whose padding is poisoned.
         * @tparam T An element type a float converts to.
         */
        template<typename T>
        class PoisonedOperand final
        {
            public:
                /** @brief Returns the value of element (e, k). */
                using ValueOf = float (*)(int64_t e, int64_t k);

                /** @brief The value of every element past the extents. */
                static constexpr float K_POISON = -1024.0f;

                /** @brief Fills an edge_end x depth_end operand with @p value_of. */
                PoisonedOperand(Kernels::TileOrder order, int64_t edge_end, int64_t depth_end,
                                ValueOf value_of)
                    : edge_end_(edge_end), depth_end_(depth_end), value_of_(value_of),
                      access_(order == Kernels::TileOrder::DepthContiguous
                                  ? Kernels::OperandAccess{padded(depth_end), 1, false}
                                  : Kernels::OperandAccess{1, padded(edge_end), false}),
                      elements_(static_cast<std::size_t>(padded(edge_end) * padded(depth_end)),
                                static_cast<T>(K_POISON))
                {
                    for (int64_t e = 0; e < edge_end; ++e)
                        for (int64_t k = 0; k < depth_end; ++k)
                            elements_[static_cast<std::size_t>(access_.index(e, k))] =
                                static_cast<T>(value_of(e, k));
                }

                /** @brief Returns every element, padding included. */
                [[nodiscard]] const std::vector<T>& elements() const noexcept
                {
                    return elements_;
                }

                /** @brief Returns the access that reads the operand as (e, k). */
                [[nodiscard]] const Kernels::OperandAccess& access() const noexcept
                {
                    return access_;
                }

                /**
                 * @brief Returns the edge x depth tile at (edge0, k0) line by line of e, zeros past
                 *        the extents: what a stage must hold.
                 */
                [[nodiscard]] std::vector<float> tile(int64_t edge0, int64_t k0, int edge,
                                                      int depth) const
                {
                    std::vector<float> values;
                    for (int64_t e = edge0; e < edge0 + edge; ++e)
                        for (int64_t k = k0; k < k0 + depth; ++k)
                            values.push_back(e < edge_end_ && k < depth_end_ ? value_of_(e, k)
                                                                             : 0.0f);
                    return values;
                }

            private:
                /** @brief Returns @p extent rounded up to 8 elements. */
                [[nodiscard]] static constexpr int64_t padded(int64_t extent) noexcept
                {
                    return (extent + 7) / 8 * 8;
                }

                /// @brief The edge extent.
                int64_t edge_end_;

                /// @brief The depth extent.
                int64_t depth_end_;

                /// @brief Gives the value of an element.
                ValueOf value_of_;

                /// @brief Reads the operand as (e, k).
                Kernels::OperandAccess access_;

                /// @brief The elements and their padding.
                std::vector<T> elements_;
        };

        /** @brief Returns a value from 1 to 1021 that neighbouring elements do not share. */
        [[nodiscard]] inline float distinct_value(int64_t e, int64_t k) noexcept
        {
            return static_cast<float>(1 + (37 * e + 101 * k) % 1021);
        }
    } // namespace Test
} // namespace SushiBLAS
