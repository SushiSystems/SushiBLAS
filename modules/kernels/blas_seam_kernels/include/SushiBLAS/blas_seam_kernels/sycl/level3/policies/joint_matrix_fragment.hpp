/**************************************************************************/
/* joint_matrix_fragment.hpp                                              */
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
 * @file joint_matrix_fragment.hpp
 * @brief Declares how joint_matrix fragments meet local memory and hand their sums over.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Names the orders of the matrix extension. */
                using MatrixLayout = sycl::ext::oneapi::experimental::matrix::layout;

                /** @brief Names the operands of the matrix extension. */
                using MatrixUse = sycl::ext::oneapi::experimental::matrix::use;

                /** @brief Names one HALF fragment of an operand held by a sub-group. */
                template<MatrixUse Use, int Rows, int Cols, MatrixLayout Layout>
                using HalfFragment = sycl::ext::oneapi::experimental::matrix::joint_matrix<
                    sycl::sub_group, sycl::half, Use, static_cast<std::size_t>(Rows),
                    static_cast<std::size_t>(Cols), Layout>;

                /** @brief Names one FLOAT32 fragment of C held by a sub-group. */
                template<int Rows, int Cols>
                using SumFragment = sycl::ext::oneapi::experimental::matrix::joint_matrix<
                    sycl::sub_group, float, MatrixUse::accumulator,
                    static_cast<std::size_t>(Rows), static_cast<std::size_t>(Cols)>;

                /** @brief Returns a pointer into local memory as the matrix extension takes it. */
                template<typename T>
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE inline auto local_matrix_ptr(T* p) noexcept
                {
                    return sycl::address_space_cast<sycl::access::address_space::local_space,
                                                    sycl::access::decorated::no>(p);
                }

                /**
                 * @brief Stores one fragment to a window of Rows x Cols floats and hands each
                 *        lane's share to @p emit; a fragment that begins outside C is skipped.
                 * @tparam Lanes Work-items of the sub-group.
                 * @tparam Emit A MatrixBlockEmitter or TransposedEmitter.
                 * @pre No other sub-group uses @p window.
                 */
                template<int Rows, int Cols, int Lanes, typename Emit>
                SUSHIBLAS_ALWAYS_INLINE inline void emit_fragment(
                    const sycl::sub_group& group, int lane, const SumFragment<Rows, Cols>& sum,
                    float* window, int row0, int col0, const Emit& emit)
                {
                    static_assert(Rows * Cols % Lanes == 0, "the lanes share a fragment evenly");
                    if (!emit.holds(row0, col0))
                        return;
                    joint_matrix_store(group, sum, local_matrix_ptr(window),
                                       static_cast<std::size_t>(Cols), MatrixLayout::row_major);
                    sycl::group_barrier(group);
                    #pragma unroll
                    for (int i = 0; i < Rows * Cols / Lanes; ++i)
                    {
                        const int e = lane + i * Lanes;
                        const Indexing::GridCoord at = Indexing::fragment_element(e, Cols);
                        emit(row0 + static_cast<int>(at.row), col0 + static_cast<int>(at.col),
                             window[e]);
                    }
                    sycl::group_barrier(group);
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
