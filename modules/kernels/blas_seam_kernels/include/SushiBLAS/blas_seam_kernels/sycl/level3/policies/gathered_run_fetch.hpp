/**************************************************************************/
/* gathered_run_fetch.hpp                                                 */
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
 * @file gathered_run_fetch.hpp
 * @brief Declares the fetch that reads a run of a FLOAT32 operand from a computed offset.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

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
                 * @brief Reads a run of a gathered FLOAT32 operand for RegisterPrefetchStage.
                 * @tparam Access As GatheredOperandTraits takes it.
                 * @tparam FullWidth Whether every load reads 4 floats; else the width decides.
                 */
                template<typename Access, bool FullWidth>
                struct GatheredRunFetch
                {
                    using Element = float;                /**< An element of the operand. */
                    using Fragment = sycl::vec<float, 4>; /**< Four units of the tile. */
                    static constexpr int K_STEPS = 1;     /**< K-steps of one unit. */

                    /** @brief Names the part of the operand a block reads. */
                    using Block = TiledOperandBlock<float, Access>;

                    /** @brief Returns the units of edge elements e to e + 3 at K-step @p k. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment along_edge(
                        const Block& operand, int64_t e, int64_t k) noexcept
                    {
                        return run<1, 0>(operand, e, k);
                    }

                    /** @brief Returns the units of K-steps k to k + 3 at edge element @p e. */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment along_depth(
                        const Block& operand, int64_t e, int64_t k) noexcept
                    {
                        return run<0, 1>(operand, e, k);
                    }

                    private:
                        /** @brief Returns four units from (e, k) on, each step (StepE, StepK). */
                        template<int StepE, int StepK>
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment run(
                            const Block& operand, int64_t e, int64_t k) noexcept
                        {
                            if (FullWidth || operand.width == 4)
                                return whole_run(operand, e, k);
                            Fragment units(0.0f);
                            #pragma unroll
                            for (int l = 0; l < 4; ++l)
                                units[l] = element(operand, e + l * StepE, k + l * StepK);
                            return units;
                        }

                        /** @brief Returns the four floats at (e, k), which one load reads. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static Fragment whole_run(
                            const Block& operand, int64_t e, int64_t k) noexcept
                        {
                            const int64_t at = operand.access.offset(e, k);
                            const bool stored =
                                at >= 0 && e < operand.edge_end && k < operand.depth_end;
                            return stored
                                       ? *reinterpret_cast<const Fragment*>(operand.data + at)
                                       : Fragment(0.0f);
                        }

                        /** @brief Returns the float at (e, k), zero past an edge. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE static float element(
                            const Block& operand, int64_t e, int64_t k) noexcept
                        {
                            const int64_t at = operand.access.offset(e, k);
                            const bool stored =
                                at >= 0 && e < operand.edge_end && k < operand.depth_end;
                            return stored ? operand.data[at] : 0.0f;
                        }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
