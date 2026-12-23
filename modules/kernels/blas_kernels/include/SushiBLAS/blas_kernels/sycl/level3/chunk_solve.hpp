/**************************************************************************/
/* chunk_solve.hpp                                                        */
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
 * @file chunk_solve.hpp
 * @brief Declares ChunkSolve, which solves one sub-group chunk of a triangular substitution.
 * @author Mustafa Garip
 * @see modules/kernels/blas_kernels/README.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <utility>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/staged_row.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            /**
             * @brief Solves one chunk of a substitution on a sub-group, a lane a row: lane c
             *        divides at step c and hands its value to the lanes below, which subtract
             *        their term of it, so every row subtracts in step order.
             * @tparam Divisor PreparedDivisor or UnitDivisor.
             * @tparam Update A type whose subtract(sum, term, solved) updates a running value.
             * @see modules/kernels/blas_kernels/README.md
             */
            template<typename Wide, typename Divisor, typename Update>
            class ChunkSolve
            {
                public:
                    /**
                     * @brief Binds the sub-group and the calling lane's row and divisor.
                     * @pre row.steps holds no step from the lane's own on, and a lane without a row
                     *      holds no step and a divisor and a running value the divisor covers.
                     */
                    SUSHIBLAS_ALWAYS_INLINE ChunkSolve(const sycl::sub_group& lanes,
                                                       const StagedRow<Wide>& row,
                                                       const Divisor& divisor,
                                                       const Update& update)
                        : lanes_(lanes), row_(row), divisor_(divisor), update_(update),
                          width_(static_cast<std::int32_t>(lanes.get_local_linear_range())),
                          lane_(static_cast<std::int32_t>(lanes.get_local_linear_id()))
                    {

                    }

                    /**
                     * @brief Returns the lane's solved value, from its running value @p sum: by
                     *        refined quotients, and again by full ones when a dividend needs it.
                     * @pre Every lane of the sub-group calls it.
                     */
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Wide solved(Wide sum) const
                    {
                        const Pass refined = pass<true>(sum);
                        if constexpr (!Divisor::K_COVERS_EVERY_VALUE)
                        {
                            if (!sycl::all_of_group(lanes_, divisor_.covers(refined.dividend)))
                                return pass<false>(sum).value;
                        }
                        return refined.value;
                    }

                private:
                    /** @brief Holds what one pass over the steps leaves in a lane. */
                    struct Pass
                    {
                        Wide value;    /**< The running value, the solved one after its step. */
                        Wide dividend; /**< The running value the lane divided. */
                    };

                    /**
                     * @brief Runs every step once, its quotients refined, or full a step at a
                     *        time, so the kernel holds one copy of the division.
                     */
                    template<bool K_REFINED>
                    [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE Pass pass(Wide sum) const
                    {
                        Pass state{sum, sum};
                        std::int32_t from = 0;
                        if constexpr (K_REFINED)
                        {
                            for (; from + K_CHUNK_TERMS <= width_; from += K_CHUNK_TERMS)
                                take_batch<K_REFINED>(
                                    state, from,
                                    std::make_integer_sequence<std::int32_t, K_CHUNK_TERMS>{});
                        }
                        for (; from < width_; ++from)
                            take_batch<K_REFINED>(state, from,
                                                  std::integer_sequence<std::int32_t, 0>{});
                        return state;
                    }

                    /** @brief Runs steps @p from + U, their terms read before the first of them. */
                    template<bool K_REFINED, std::int32_t... U>
                    SUSHIBLAS_ALWAYS_INLINE void take_batch(
                        Pass& state, std::int32_t from,
                        std::integer_sequence<std::int32_t, U...>) const
                    {
                        const std::uint32_t steps = row_.batch(from);
                        const Wide terms[] = {row_.term(from + U, ((steps >> U) & 1U) != 0U)...};
                        (take_step<K_REFINED>(state, from + U, ((steps >> U) & 1U) != 0U,
                                              terms[U]),
                         ...);
                    }

                    /** @brief Divides on lane @p c and subtracts its value where @p held. */
                    template<bool K_REFINED>
                    SUSHIBLAS_ALWAYS_INLINE void take_step(Pass& state, std::int32_t c, bool held,
                                                           Wide term) const
                    {
                        if (lane_ == c)
                        {
                            state.dividend = state.value;
                            state.value = K_REFINED ? divisor_.refined(state.value)
                                                    : divisor_.quotient(state.value);
                        }
                        const Wide solved = sycl::select_from_group(lanes_, state.value,
                                                                    static_cast<std::size_t>(c));
                        if (held)
                            update_.subtract(state.value, term, solved);
                    }

                    /// @brief The sub-group, a lane a step.
                    sycl::sub_group lanes_;

                    /// @brief The lane's terms of the steps before its own.
                    StagedRow<Wide> row_;

                    /// @brief The divisor of the lane's step.
                    Divisor divisor_;

                    /// @brief How a term enters a running value.
                    Update update_;

                    /// @brief Lanes of the sub-group.
                    std::int32_t width_;

                    /// @brief The calling lane.
                    std::int32_t lane_;
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
