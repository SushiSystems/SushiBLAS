/**************************************************************************/
/* float_run.hpp                                                          */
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
 * @file float_run.hpp
 * @brief Declares the read of four neighbouring floats in loads as wide as their alignment.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Returns the four floats from @p p, read in loads of @p width floats; a
                 *        load whose first float lies at or past @p limit reads zeros, as does
                 *        every load when @p line_ok is false.
                 * @pre width is 4, 2 or 1; p is 4 * width-byte aligned and lies in the matrix
                 *      when line_ok holds and first < limit.
                 */
                SUSHIBLAS_ALWAYS_INLINE inline sycl::vec<float, 4> load_float_run(
                    const float* p, int64_t first, int64_t limit, bool line_ok,
                    int width) noexcept
                {
                    using Vec4 = sycl::vec<float, 4>;
                    using Vec2 = sycl::vec<float, 2>;
                    if (width == 4)
                        return (line_ok && first < limit) ? *reinterpret_cast<const Vec4*>(p)
                                                          : Vec4(0.0f);
                    Vec4 run(0.0f);
                    if (width == 2)
                    {
                        #pragma unroll
                        for (int j = 0; j < 2; ++j)
                        {
                            if (line_ok && first + 2 * j < limit)
                            {
                                const Vec2 pair = *reinterpret_cast<const Vec2*>(p + 2 * j);
                                run[2 * j] = pair[0];
                                run[2 * j + 1] = pair[1];
                            }
                        }
                        return run;
                    }
                    #pragma unroll
                    for (int l = 0; l < 4; ++l)
                    {
                        if (line_ok && first + l < limit)
                            run[l] = p[l];
                    }
                    return run;
                }

                /**
                 * @brief Reads a run of a strided FLOAT32 operand for RegisterPrefetchStage.
                 * @tparam FullWidth Whether every load reads 4 floats; else the width decides.
                 */
                template<bool FullWidth>
                struct FloatRunFetch
                {
                    using Element = float;                /**< An element of the operand. */
                    using Fragment = sycl::vec<float, 4>; /**< Four units of the tile. */
                    static constexpr int K_STEPS = 1;     /**< K-steps of one unit. */

                    /** @brief Names the part of the operand a block reads. */
                    using Block = TiledOperandBlock<float, OperandAccess>;

                    /** @brief Returns the units of edge elements e to e + 3 at K-step @p k. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment along_edge(
                        const Block& operand, int64_t e, int64_t k) noexcept
                    {
                        return run(operand.data, e + k * operand.access.col, e, operand.edge_end,
                                   k < operand.depth_end, operand.width);
                    }

                    /** @brief Returns the units of K-steps k to k + 3 at edge element @p e. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment along_depth(
                        const Block& operand, int64_t e, int64_t k) noexcept
                    {
                        return run(operand.data, e * operand.access.row + k, k, operand.depth_end,
                                   e < operand.edge_end, operand.width);
                    }

                    private:
                        /**
                         * @brief Returns the four floats at data[offset], as load_float_run does.
                         * @param offset Names no element when the first float is past an edge.
                         */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment run(
                            const float* data, int64_t offset, int64_t first, int64_t limit,
                            bool line_ok, int width) noexcept
                        {
                            const bool ok = line_ok && first < limit;
                            if constexpr (FullWidth)
                                return ok ? *reinterpret_cast<const Fragment*>(data + offset)
                                          : Fragment(0.0f);
                            else
                                return load_float_run(ok ? data + offset : data, first, limit,
                                                      line_ok, width);
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
