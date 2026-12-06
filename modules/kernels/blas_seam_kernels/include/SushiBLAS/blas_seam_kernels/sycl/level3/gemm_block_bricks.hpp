/**************************************************************************/
/* gemm_block_bricks.hpp                                                  */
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
 * @file gemm_block_bricks.hpp
 * @brief Declares the register-block bricks the GEMM kernels share: clear, outer product and store.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/launch/force_inline.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Sets every accumulator of a work-item's register block to zero.
                 * @tparam Unroll Whether each loop carries `#pragma unroll`.
                 */
                template<bool Unroll, typename W, int Rows, int Cols>
                SUSHIBLAS_ALWAYS_INLINE void clear_block(W (&acc)[Rows][Cols]) noexcept
                {
                    if constexpr (Unroll)
                    {
                        #pragma unroll
                        for (int ii = 0; ii < Rows; ++ii)
                            #pragma unroll
                            for (int jj = 0; jj < Cols; ++jj)
                                acc[ii][jj] = W(0);
                    }
                    else
                    {
                        for (int ii = 0; ii < Rows; ++ii)
                            for (int jj = 0; jj < Cols; ++jj)
                                acc[ii][jj] = W(0);
                    }
                }

                /**
                 * @brief Adds the outer product of one K-step's row and column registers to the
                 *        block, one fused multiply-add per element.
                 * @tparam Unroll Whether each loop carries `#pragma unroll`.
                 */
                template<bool Unroll, typename W, typename T, int Rows, int Cols>
                SUSHIBLAS_ALWAYS_INLINE void outer_product_add(W (&acc)[Rows][Cols],
                                                               const T (&reg_a)[Rows],
                                                               const T (&reg_b)[Cols]) noexcept
                {
                    if constexpr (Unroll)
                    {
                        #pragma unroll
                        for (int ii = 0; ii < Rows; ++ii)
                            #pragma unroll
                            for (int jj = 0; jj < Cols; ++jj)
                                SUSHIBLAS_INLINE_CALL acc[ii][jj] = Kernels::Detail::multiply_add(
                                    W(reg_a[ii]), W(reg_b[jj]), acc[ii][jj]);
                    }
                    else
                    {
                        for (int ii = 0; ii < Rows; ++ii)
                            for (int jj = 0; jj < Cols; ++jj)
                                acc[ii][jj] = Kernels::Detail::multiply_add(W(reg_a[ii]), W(reg_b[jj]),
                                                                            acc[ii][jj]);
                    }
                }

                /**
                 * @brief Hands each element of a Rows x Cols register block that lies inside the
                 *        m x n C to the store.
                 * @tparam Unroll Whether each loop carries `#pragma unroll`.
                 * @param row_of Maps a block row to its row of C; col_of the same for columns.
                 * @param value_of Returns the sum of block element (ii, jj).
                 */
                template<bool Unroll, int Rows, int Cols, typename Store, typename T, typename RowOf,
                         typename ColOf, typename ValueOf>
                SUSHIBLAS_ALWAYS_INLINE void store_block(const Store& store, T* c, int64_t m,
                                                         int64_t n, const RowOf& row_of,
                                                         const ColOf& col_of,
                                                         const ValueOf& value_of)
                {
                    if constexpr (Unroll)
                    {
                        #pragma unroll
                        for (int ii = 0; ii < Rows; ++ii)
                        {
                            int64_t global_row = 0;
                            SUSHIBLAS_INLINE_CALL global_row = row_of(ii);
                            if (global_row >= m)
                                continue;

                            #pragma unroll
                            for (int jj = 0; jj < Cols; ++jj)
                            {
                                int64_t global_col = 0;
                                SUSHIBLAS_INLINE_CALL global_col = col_of(jj);
                                if (global_col >= n)
                                    continue;

                                SUSHIBLAS_INLINE_CALL store(c, global_row, global_col,
                                                            value_of(ii, jj));
                            }
                        }
                    }
                    else
                    {
                        for (int ii = 0; ii < Rows; ++ii)
                        {
                            const int64_t global_row = row_of(ii);
                            if (global_row >= m)
                                continue;

                            for (int jj = 0; jj < Cols; ++jj)
                            {
                                const int64_t global_col = col_of(jj);
                                if (global_col >= n)
                                    continue;

                                store(c, global_row, global_col, value_of(ii, jj));
                            }
                        }
                    }
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
