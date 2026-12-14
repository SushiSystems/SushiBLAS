/**************************************************************************/
/* gemm_local_tiled.hpp                                                   */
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
/*                                                                        */
/* Tiling ported from portBLAS, Copyright (C) Codeplay Software Limited   */
/* Apache-2.0, see NOTICE.md                                              */
/**************************************************************************/

/**
 * @file gemm_local_tiled.hpp
 * @brief Declares the GEMM kernel that tiles its operands through local memory.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/blas_seam_kernels_log_category.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_block_bricks.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Holds the accumulator byte budget per work-item of the LOCAL_TILED variant.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                inline constexpr std::size_t K_LOCAL_ACC_BYTES = 256;

                /**
                 * @brief Double-buffered 2-stage FP32 GEMM kernel specialized by operand layout,
                 *        using Ampere cp.async, 4x8 conflict-free warp tiling, and L2 CTA swizzle.
                 * @tparam Shape A 16x16 GemmTileShape of float (Large or Dense).
                 * @tparam AccessA Operand accessor for A; @tparam AccessB Operand accessor for B.
                 */
                template<typename Shape, typename AccessA, typename AccessB,
                         bool AColMajor, bool BRowMajor, int KUnroll,
                         typename Out, typename Store>
                struct FastFloatTiledKernel
                {
                    using Vec4 = sycl::vec<float, 4>; /**< 128-bit float vector. */
                    static constexpr int K_BM = Shape::K_BLOCK_M; /**< Block rows. */
                    static constexpr int K_BN = Shape::K_BLOCK_N; /**< Block columns. */
                    static constexpr int K_TK = Shape::K_TILE_K; /**< K tile depth. */
                    static constexpr int K_WG_R = Shape::K_WG_ROWS; /**< Work-group rows (16). */
                    static constexpr int K_WG_C = Shape::K_WG_COLS; /**< Work-group cols (16). */
                    static constexpr int K_WG = Shape::K_WG_ITEMS; /**< Work-group items (256). */
                    static constexpr int K_IR = Shape::K_ITEM_ROWS; /**< Item rows (4 or 8). */
                    static constexpr int K_IC = Shape::K_ITEM_COLS; /**< Item cols (4 or 8). */
                    static constexpr int K_ALD = Shape::K_TILE_A_LD; /**< Padded A tile stride. */
                    static constexpr int K_BLD = Shape::K_TILE_B_LD; /**< Padded B tile stride. */
                    static constexpr int K_SA_FRAGS = (K_TK * K_ALD) / 4; /**< Vec4s per A stage. */
                    static constexpr int K_SB_FRAGS = (K_TK * K_BLD) / 4; /**< Vec4s per B stage. */
                    static constexpr int K_A_LOADS = (K_BM * K_TK) / (K_WG * 4); /**< A loads/item. */
                    static constexpr int K_B_LOADS = (K_TK * K_BN) / (K_WG * 4); /**< B loads/item. */
                    static constexpr bool K_A_VEC = GemmOperandTraits<AccessA>::K_VECTOR_FETCH; /**< Vector A. */
                    static constexpr bool K_B_VEC = GemmOperandTraits<AccessB>::K_VECTOR_FETCH; /**< Vector B. */
                    static constexpr bool K_A_CP = K_A_VEC && AColMajor && K_HAS_CP_ASYNC; /**< Async A. */
                    static constexpr bool K_B_CP = K_B_VEC && BRowMajor && K_HAS_CP_ASYNC; /**< Async B. */
                    static constexpr bool K_A_DIRECT = K_A_CP || !K_A_VEC; /**< A writes SMEM in load_a. */
                    static constexpr bool K_B_DIRECT = K_B_CP || !K_B_VEC; /**< B writes SMEM in load_b. */
                    static constexpr bool K_ANY_CP = K_A_CP || K_B_CP; /**< Uses cp.async. */
                    static constexpr bool K_DBUF_REGS =
                        (K_IR * K_IC <= 16) || (K_A_CP && K_B_CP); /**< Double-buffer LDS regs. */

                    int64_t m; /**< Rows of C. */
                    int64_t n; /**< Columns of C. */
                    int64_t k; /**< Depth of the product. */
                    const float* a; /**< First element of A. */
                    AccessA a_acc; /**< Accessor of op(A). */
                    int64_t str_a; /**< Batch stride of A. */
                    const float* b; /**< First element of B. */
                    AccessB b_acc; /**< Accessor of op(B). */
                    int64_t str_b; /**< Batch stride of B. */
                    Out* c; /**< First element of C. */
                    int64_t str_c; /**< Batch stride of C. */
                    Store store; /**< Store functor for C. */
                    DepthSlices slices; /**< Optional depth slices. */
                    sycl::local_accessor<Vec4, 1> tile_a; /**< Two ping-pong stages of A. */
                    sycl::local_accessor<Vec4, 1> tile_b; /**< Two ping-pong stages of B. */

                    /** @brief Loads A tile into shared memory via cp.async, off-diagonal Vec4, or register prefetch. */
                    SUSHIBLAS_ALWAYS_INLINE void load_a(
                        int st, int64_t k0, int64_t row0, int64_t depth_end,
                        const float* A, int tid, Vec4 (&pref_a)[K_A_LOADS]) const noexcept
                    {
                        if constexpr (K_A_CP)
                        {
                            #pragma unroll
                            for (int i = 0; i < K_A_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                const int r = (v % (K_BM / 4)) * 4;
                                const int c_k = v / (K_BM / 4);
                                const int64_t gr = row0 + r;
                                const int64_t gc = k0 + c_k;
                                const bool ok = (gr < m && gc < depth_end);
                                const float* src = ok ? (A + gr + gc * a_acc.col) : A;
                                cp_async_16(&tile_a[static_cast<std::size_t>(
                                                st * K_SA_FRAGS + (c_k * K_ALD + r) / 4)],
                                            src, ok);
                            }
                        }
                        else if constexpr (!K_A_VEC)
                        {
                            const int64_t s_lead =
                                (a_acc.stored.row == 1) ? a_acc.stored.col : a_acc.stored.row;
                            const bool sym_aligned =
                                ((reinterpret_cast<std::uintptr_t>(A) & 15u) == 0u) &&
                                ((s_lead & 3) == 0) && ((m & 3) == 0) && ((depth_end & 3) == 0);
                            const bool strict_stored =
                                a_acc.upper ? (row0 + K_BM <= k0) : (row0 >= k0 + K_TK);
                            const bool strict_mirrored =
                                a_acc.upper ? (row0 >= k0 + K_TK) : (row0 + K_BM <= k0);

                            if (sym_aligned && (strict_stored || strict_mirrored))
                            {
                                const bool col_contig =
                                    strict_stored ? (a_acc.stored.row == 1)
                                                  : (a_acc.stored.col == 1);
                                const int st_base = st * K_SA_FRAGS;
                                constexpr int K_STEP_A = K_ALD / 4;
                                if (col_contig)
                                {
#if defined(__clang__)
                                    #pragma clang loop unroll(disable)
#endif
                                    for (int i = 0; i < K_A_LOADS; ++i)
                                    {
                                        const int v = tid + i * K_WG;
                                        const int r = (v % (K_BM / 4)) * 4;
                                        const int c_k = v / (K_BM / 4);
                                        const int64_t gr = row0 + r;
                                        const int64_t gc = k0 + c_k;
                                        tile_a[static_cast<std::size_t>(
                                            st_base + c_k * K_STEP_A + (r >> 2))] =
                                            (gr < m && gc < depth_end)
                                                ? *reinterpret_cast<const Vec4*>(
                                                      A + gr + gc * s_lead)
                                                : Vec4(0.0f);
                                    }
                                }
                                else
                                {
#if defined(__clang__)
                                    #pragma clang loop unroll(disable)
#endif
                                    for (int i = 0; i < K_A_LOADS; ++i)
                                    {
                                        const int v = tid + i * K_WG;
                                        const int r = v / (K_TK / 4);
                                        const int c_k = (v % (K_TK / 4)) * 4;
                                        const int64_t gr = row0 + r;
                                        const int64_t gc = k0 + c_k;
                                        const Vec4 val =
                                            (gr < m && gc < depth_end)
                                                ? *reinterpret_cast<const Vec4*>(
                                                      A + gr * s_lead + gc)
                                                : Vec4(0.0f);
                                        const int base = st_base + c_k * K_STEP_A + (r >> 2);
                                        const int lane_r = r & 3;
                                        tile_a[static_cast<std::size_t>(base + 0 * K_STEP_A)]
                                              [lane_r] = val[0];
                                        tile_a[static_cast<std::size_t>(base + 1 * K_STEP_A)]
                                              [lane_r] = val[1];
                                        tile_a[static_cast<std::size_t>(base + 2 * K_STEP_A)]
                                              [lane_r] = val[2];
                                        tile_a[static_cast<std::size_t>(base + 3 * K_STEP_A)]
                                              [lane_r] = val[3];
                                    }
                                }
                                return;
                            }

#if defined(__clang__)
                            #pragma clang loop unroll(disable)
#endif
                            for (int i = 0; i < K_A_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                const int r = (v % (K_BM / 4)) * 4;
                                const int c_k = v / (K_BM / 4);
                                const int64_t gc = k0 + c_k;
                                Vec4 val(0.0f);
                                if (gc < depth_end)
                                {
                                    const int64_t gr = row0 + r;
                                    if (gr + 0 < m) val[0] = a_acc.at(A, gr + 0, gc);
                                    if (gr + 1 < m) val[1] = a_acc.at(A, gr + 1, gc);
                                    if (gr + 2 < m) val[2] = a_acc.at(A, gr + 2, gc);
                                    if (gr + 3 < m) val[3] = a_acc.at(A, gr + 3, gc);
                                }
                                tile_a[static_cast<std::size_t>(
                                    st * K_SA_FRAGS + (c_k * K_ALD + r) / 4)] = val;
                            }
                        }
                        else
                        {
                            #pragma unroll
                            for (int i = 0; i < K_A_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                if constexpr (AColMajor)
                                {
                                    const int r = (v % (K_BM / 4)) * 4;
                                    const int c_k = v / (K_BM / 4);
                                    const int64_t gr = row0 + r;
                                    const int64_t gc = k0 + c_k;
                                    pref_a[i] = (gr < m && gc < depth_end)
                                                    ? *reinterpret_cast<const Vec4*>(
                                                          A + gr + gc * a_acc.col)
                                                    : Vec4(0.0f);
                                }
                                else
                                {
                                    const int r = v / (K_TK / 4);
                                    const int c_k = (v % (K_TK / 4)) * 4;
                                    const int64_t gr = row0 + r;
                                    const int64_t gc = k0 + c_k;
                                    pref_a[i] = (gr < m && gc < depth_end)
                                                    ? *reinterpret_cast<const Vec4*>(
                                                          A + gr * a_acc.row + gc)
                                                    : Vec4(0.0f);
                                }
                            }
                        }
                    }

                    /** @brief Deposits prefetched A registers into shared memory when not written directly. */
                    SUSHIBLAS_ALWAYS_INLINE void store_a(
                        int st, int tid, const Vec4 (&pref_a)[K_A_LOADS]) const noexcept
                    {
                        if constexpr (!K_A_DIRECT)
                        {
                            #pragma unroll
                            for (int i = 0; i < K_A_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                if constexpr (AColMajor)
                                {
                                    const int r = (v % (K_BM / 4)) * 4;
                                    const int c_k = v / (K_BM / 4);
                                    tile_a[static_cast<std::size_t>(
                                        st * K_SA_FRAGS + (c_k * K_ALD + r) / 4)] = pref_a[i];
                                }
                                else
                                {
                                    const int r = v / (K_TK / 4);
                                    const int c_k = (v % (K_TK / 4)) * 4;
                                    #pragma unroll
                                    for (int l = 0; l < 4; ++l)
                                        tile_a[static_cast<std::size_t>(
                                            st * K_SA_FRAGS + ((c_k + l) * K_ALD + r) / 4)][r & 3] =
                                            pref_a[i][l];
                                }
                            }
                        }
                    }

                    /** @brief Loads B tile into shared memory via cp.async, off-diagonal Vec4, or register prefetch. */
                    SUSHIBLAS_ALWAYS_INLINE void load_b(
                        int st, int64_t k0, int64_t col0, int64_t depth_end,
                        const float* B, int tid, Vec4 (&pref_b)[K_B_LOADS]) const noexcept
                    {
                        if constexpr (K_B_CP)
                        {
                            #pragma unroll
                            for (int i = 0; i < K_B_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                const int r_k = v / (K_BN / 4);
                                const int c_n = (v % (K_BN / 4)) * 4;
                                const int64_t gr = k0 + r_k;
                                const int64_t gc = col0 + c_n;
                                const bool ok = (gr < depth_end && gc < n);
                                const float* src = ok ? (B + gr * b_acc.row + gc) : B;
                                cp_async_16(&tile_b[static_cast<std::size_t>(
                                                st * K_SB_FRAGS + (r_k * K_BLD + c_n) / 4)],
                                            src, ok);
                            }
                        }
                        else if constexpr (!K_B_VEC)
                        {
                            const int64_t s_lead =
                                (b_acc.stored.row == 1) ? b_acc.stored.col : b_acc.stored.row;
                            const bool sym_aligned =
                                ((reinterpret_cast<std::uintptr_t>(B) & 15u) == 0u) &&
                                ((s_lead & 3) == 0) && ((n & 3) == 0) && ((depth_end & 3) == 0);
                            const bool strict_stored =
                                b_acc.upper ? (k0 + K_TK <= col0) : (k0 >= col0 + K_BN);
                            const bool strict_mirrored =
                                b_acc.upper ? (k0 >= col0 + K_BN) : (k0 + K_TK <= col0);

                            if (sym_aligned && (strict_stored || strict_mirrored))
                            {
                                const bool row_contig =
                                    strict_stored ? (b_acc.stored.col == 1)
                                                  : (b_acc.stored.row == 1);
                                const int st_base = st * K_SB_FRAGS;
                                constexpr int K_STEP_B = K_BLD / 4;
                                if (row_contig)
                                {
#if defined(__clang__)
                                    #pragma clang loop unroll(disable)
#endif
                                    for (int i = 0; i < K_B_LOADS; ++i)
                                    {
                                        const int v = tid + i * K_WG;
                                        const int r_k = v / (K_BN / 4);
                                        const int c_n = (v % (K_BN / 4)) * 4;
                                        const int64_t gr = k0 + r_k;
                                        const int64_t gc = col0 + c_n;
                                        tile_b[static_cast<std::size_t>(
                                            st_base + r_k * K_STEP_B + (c_n >> 2))] =
                                            (gr < depth_end && gc < n)
                                                ? *reinterpret_cast<const Vec4*>(
                                                      B + gr * s_lead + gc)
                                                : Vec4(0.0f);
                                    }
                                }
                                else
                                {
#if defined(__clang__)
                                    #pragma clang loop unroll(disable)
#endif
                                    for (int i = 0; i < K_B_LOADS; ++i)
                                    {
                                        const int v = tid + i * K_WG;
                                        const int r_k = (v % (K_TK / 4)) * 4;
                                        const int c_n = v / (K_TK / 4);
                                        const int64_t gr = k0 + r_k;
                                        const int64_t gc = col0 + c_n;
                                        const Vec4 val =
                                            (gr < depth_end && gc < n)
                                                ? *reinterpret_cast<const Vec4*>(
                                                      B + gr + gc * s_lead)
                                                : Vec4(0.0f);
                                        const int base = st_base + r_k * K_STEP_B + (c_n >> 2);
                                        const int lane_c = c_n & 3;
                                        tile_b[static_cast<std::size_t>(base + 0 * K_STEP_B)]
                                              [lane_c] = val[0];
                                        tile_b[static_cast<std::size_t>(base + 1 * K_STEP_B)]
                                              [lane_c] = val[1];
                                        tile_b[static_cast<std::size_t>(base + 2 * K_STEP_B)]
                                              [lane_c] = val[2];
                                        tile_b[static_cast<std::size_t>(base + 3 * K_STEP_B)]
                                              [lane_c] = val[3];
                                    }
                                }
                                return;
                            }

#if defined(__clang__)
                            #pragma clang loop unroll(disable)
#endif
                            for (int i = 0; i < K_B_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                const int r_k = v / (K_BN / 4);
                                const int c_n = (v % (K_BN / 4)) * 4;
                                const int64_t gr = k0 + r_k;
                                Vec4 val(0.0f);
                                if (gr < depth_end)
                                {
                                    const int64_t gc = col0 + c_n;
                                    if (gc + 0 < n) val[0] = b_acc.at(B, gr, gc + 0);
                                    if (gc + 1 < n) val[1] = b_acc.at(B, gr, gc + 1);
                                    if (gc + 2 < n) val[2] = b_acc.at(B, gr, gc + 2);
                                    if (gc + 3 < n) val[3] = b_acc.at(B, gr, gc + 3);
                                }
                                tile_b[static_cast<std::size_t>(
                                    st * K_SB_FRAGS + (r_k * K_BLD + c_n) / 4)] = val;
                            }
                        }
                        else
                        {
                            #pragma unroll
                            for (int i = 0; i < K_B_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                if constexpr (BRowMajor)
                                {
                                    const int r_k = v / (K_BN / 4);
                                    const int c_n = (v % (K_BN / 4)) * 4;
                                    const int64_t gr = k0 + r_k;
                                    const int64_t gc = col0 + c_n;
                                    pref_b[i] = (gr < depth_end && gc < n)
                                                    ? *reinterpret_cast<const Vec4*>(
                                                          B + gr * b_acc.row + gc)
                                                    : Vec4(0.0f);
                                }
                                else
                                {
                                    const int r_k = (v % (K_TK / 4)) * 4;
                                    const int c_n = v / (K_TK / 4);
                                    const int64_t gr = k0 + r_k;
                                    const int64_t gc = col0 + c_n;
                                    pref_b[i] = (gr < depth_end && gc < n)
                                                    ? *reinterpret_cast<const Vec4*>(
                                                          B + gr + gc * b_acc.col)
                                                    : Vec4(0.0f);
                                }
                            }
                        }
                    }

                    /** @brief Deposits prefetched B registers into shared memory when not written directly. */
                    SUSHIBLAS_ALWAYS_INLINE void store_b(
                        int st, int tid, const Vec4 (&pref_b)[K_B_LOADS]) const noexcept
                    {
                        if constexpr (!K_B_DIRECT)
                        {
                            #pragma unroll
                            for (int i = 0; i < K_B_LOADS; ++i)
                            {
                                const int v = tid + i * K_WG;
                                if constexpr (BRowMajor)
                                {
                                    const int r_k = v / (K_BN / 4);
                                    const int c_n = (v % (K_BN / 4)) * 4;
                                    tile_b[static_cast<std::size_t>(
                                        st * K_SB_FRAGS + (r_k * K_BLD + c_n) / 4)] = pref_b[i];
                                }
                                else
                                {
                                    const int r_k = (v % (K_TK / 4)) * 4;
                                    const int c_n = v / (K_TK / 4);
                                    #pragma unroll
                                    for (int l = 0; l < 4; ++l)
                                        tile_b[static_cast<std::size_t>(
                                            st * K_SB_FRAGS + ((r_k + l) * K_BLD + c_n) / 4)]
                                              [c_n & 3] = pref_b[i][l];
                                }
                            }
                        }
                    }

                    /** @brief Loads one K-step's A and B register fragments from shared memory. */
                    SUSHIBLAS_ALWAYS_INLINE void load_k_regs(
                        int cur_a, int cur_b, int kk, int local_row, int local_col,
                        float (&reg_a)[K_IR], float (&reg_b)[K_IC]) const noexcept
                    {
                        {
                            const Vec4 v0 = tile_a[static_cast<std::size_t>(
                                cur_a + (kk * K_ALD + local_row * 4) / 4)];
                            reg_a[0] = v0[0];
                            reg_a[1] = v0[1];
                            reg_a[2] = v0[2];
                            reg_a[3] = v0[3];
                            if constexpr (K_IR == 8)
                            {
                                const Vec4 v1 = tile_a[static_cast<std::size_t>(
                                    cur_a + (kk * K_ALD + K_WG_R * 4 + local_row * 4) / 4)];
                                reg_a[4] = v1[0];
                                reg_a[5] = v1[1];
                                reg_a[6] = v1[2];
                                reg_a[7] = v1[3];
                            }
                        }
                        {
                            const Vec4 v0 = tile_b[static_cast<std::size_t>(
                                cur_b + (kk * K_BLD + local_col * 4) / 4)];
                            reg_b[0] = v0[0];
                            reg_b[1] = v0[1];
                            reg_b[2] = v0[2];
                            reg_b[3] = v0[3];
                            if constexpr (K_IC == 8)
                            {
                                const Vec4 v1 = tile_b[static_cast<std::size_t>(
                                    cur_b + (kk * K_BLD + K_WG_C * 4 + local_col * 4) / 4)];
                                reg_b[4] = v1[0];
                                reg_b[5] = v1[1];
                                reg_b[6] = v1[2];
                                reg_b[7] = v1[3];
                            }
                        }
                    }

                    /** @brief Executes one K-step outer product from shared memory into @p acc. */
                    SUSHIBLAS_ALWAYS_INLINE void fma_k_step(
                        int cur_a, int cur_b, int kk, int local_row, int local_col,
                        float (&acc)[K_IR][K_IC]) const noexcept
                    {
                        float reg_a[K_IR];
                        float reg_b[K_IC];
                        load_k_regs(cur_a, cur_b, kk, local_row, local_col, reg_a, reg_b);
                        SUSHIBLAS_INLINE_CALL outer_product_add<true>(acc, reg_a, reg_b);
                    }

                    /** @brief Computes one K_BM x K_BN block of C for this work-group. */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<3> item) const
                    {
                        const Indexing::SliceGroup owner = Indexing::slice_group(
                            static_cast<int64_t>(item.get_group(0)), slices.count);
                        const int64_t batch_id = owner.batch;
                        const Indexing::DepthRange depth =
                            Indexing::slice_depth_range(owner.slice, slices.depth, k);

                        // Swizzle CTA order in 8-wide M-strips for L2 tile reuse.
                        const int64_t m_grps = static_cast<int64_t>(item.get_group_range(1));
                        const int64_t n_grps = static_cast<int64_t>(item.get_group_range(2));
                        const int64_t linear_g =
                            static_cast<int64_t>(item.get_group(1)) * n_grps +
                            static_cast<int64_t>(item.get_group(2));
                        constexpr int64_t K_SWIZZLE = 8;
                        const int64_t strip_blocks = K_SWIZZLE * n_grps;
                        const int64_t strip = linear_g / strip_blocks;
                        const int64_t m0_g = strip * K_SWIZZLE;
                        const int64_t strip_m =
                            (m_grps - m0_g < K_SWIZZLE) ? (m_grps - m0_g) : K_SWIZZLE;
                        const int64_t in_strip = linear_g - strip * strip_blocks;
                        const int64_t gm = m0_g + (in_strip % strip_m);
                        const int64_t gn = in_strip / strip_m;

                        const int64_t row0 = gm * K_BM;
                        const int64_t col0 = gn * K_BN;
                        if (!store.wants(row0, K_BM, col0, K_BN))
                            return;

                        // Map each 32-thread warp to a 4x8 sub-tile for bank-conflict-free LDS.128.
                        const int tid = static_cast<int>(item.get_local_id(1)) * K_WG_C +
                                        static_cast<int>(item.get_local_id(2));
                        const int warp = tid >> 5;
                        const int lane = tid & 31;
                        const int local_row = (warp >> 1) * 4 + (lane >> 3);
                        const int local_col = (warp & 1) * 8 + (lane & 7);

                        const float* A = a + batch_id * str_a;
                        const float* B = b + batch_id * str_b;
                        Out* __restrict__ C = c + batch_id * str_c + owner.slice * slices.c_stride;

                        float acc[K_IR][K_IC];
                        SUSHIBLAS_INLINE_CALL clear_block<true>(acc);

                        Vec4 pref_a[K_A_LOADS];
                        Vec4 pref_b[K_B_LOADS];

                        if (depth.begin < depth.end)
                        {
                            load_a(0, depth.begin, row0, depth.end, A, tid, pref_a);
                            load_b(0, depth.begin, col0, depth.end, B, tid, pref_b);
                            store_a(0, tid, pref_a);
                            store_b(0, tid, pref_b);
                            if constexpr (K_ANY_CP)
                            {
                                cp_async_commit();
                                cp_async_wait<0>();
                            }
                            sycl::group_barrier(item.get_group());
                        }

                        // Defer symmetric or non-cp.async loads past FMAs to keep live regs <= 128.
                        constexpr bool K_DEFER_A =
                            ((!K_A_CP && !K_B_CP) || !K_A_VEC) && (K_IR * K_IC > 16);
                        constexpr bool K_DEFER_B =
                            (!K_B_VEC || (!K_A_VEC && !K_B_CP)) && (K_IR * K_IC > 16);

                        int stage = 0;
                        for (int64_t k0 = depth.begin; k0 < depth.end; k0 += K_TK)
                        {
                            const int64_t next_k0 = k0 + K_TK;
                            const bool has_next = (next_k0 < depth.end);
                            const int next_stage = stage ^ 1;
                            if (has_next)
                            {
                                if constexpr (!K_DEFER_A)
                                    load_a(next_stage, next_k0, row0, depth.end, A, tid, pref_a);
                                if constexpr (!K_DEFER_B)
                                    load_b(next_stage, next_k0, col0, depth.end, B, tid, pref_b);
                                if constexpr (K_ANY_CP && !K_DEFER_A && !K_DEFER_B)
                                    cp_async_commit();
                            }

                            const int cur_a = stage * K_SA_FRAGS;
                            const int cur_b = stage * K_SB_FRAGS;

                            if constexpr (K_DBUF_REGS && KUnroll >= K_TK)
                            {
                                float ra[2][K_IR];
                                float rb[2][K_IC];
                                load_k_regs(cur_a, cur_b, 0, local_row, local_col, ra[0], rb[0]);
                                #pragma unroll
                                for (int kk = 0; kk < K_TK; ++kk)
                                {
                                    if (kk + 1 < K_TK)
                                        load_k_regs(cur_a, cur_b, kk + 1, local_row, local_col,
                                                    ra[(kk + 1) & 1], rb[(kk + 1) & 1]);
                                    SUSHIBLAS_INLINE_CALL outer_product_add<true>(
                                        acc, ra[kk & 1], rb[kk & 1]);
                                }
                            }
                            else if constexpr (KUnroll >= K_TK)
                            {
                                #pragma unroll
                                for (int kk = 0; kk < K_TK; ++kk)
                                    fma_k_step(cur_a, cur_b, kk, local_row, local_col, acc);
                            }
                            else if constexpr (KUnroll == 2)
                            {
                                #pragma unroll 2
                                for (int kk = 0; kk < K_TK; ++kk)
                                    fma_k_step(cur_a, cur_b, kk, local_row, local_col, acc);
                            }
                            else
                            {
                                for (int kk = 0; kk < K_TK; ++kk)
                                    fma_k_step(cur_a, cur_b, kk, local_row, local_col, acc);
                            }

                            if (has_next)
                            {
                                if constexpr (!K_DEFER_A)
                                    store_a(next_stage, tid, pref_a);
                                if constexpr (!K_DEFER_B)
                                    store_b(next_stage, tid, pref_b);
                                if constexpr (K_DEFER_A)
                                {
                                    load_a(next_stage, next_k0, row0, depth.end, A, tid, pref_a);
                                    store_a(next_stage, tid, pref_a);
                                }
                                if constexpr (K_DEFER_B)
                                {
                                    load_b(next_stage, next_k0, col0, depth.end, B, tid, pref_b);
                                    store_b(next_stage, tid, pref_b);
                                }
                                if constexpr (K_ANY_CP && (K_DEFER_A || K_DEFER_B))
                                    cp_async_commit();
                                if constexpr (K_ANY_CP)
                                    cp_async_wait<0>();
                                sycl::group_barrier(item.get_group());
                                stage = next_stage;
                            }
                        }

                        #pragma unroll
                        for (int ii = 0; ii < K_IR; ++ii)
                        {
                            const int64_t gr = row0 + Indexing::fragment_coord(local_row, ii, 4,
                                                                               K_WG_R);
                            if (gr >= m)
                                continue;
                            #pragma unroll
                            for (int jj = 0; jj < K_IC; ++jj)
                            {
                                const int64_t gc = col0 + Indexing::fragment_coord(local_col, jj, 4,
                                                                                   K_WG_C);
                                if (gc >= n)
                                    continue;
                                store(C, gr, gc, acc[ii][jj]);
                            }
                        }
                    }
                };

                /** @brief Submits FastFloatTiledKernel for compile-time operand layouts. */
                template<typename Shape, bool AColMajor, bool BRowMajor,
                         typename AccessA, typename AccessB, typename Out, typename Store>
                [[nodiscard]] sycl::event launch_fast_float_tiled(
                    sycl::queue& queue, const sycl::range<3>& global, const sycl::range<3>& local,
                    int64_t m, int64_t n, int64_t k,
                    const float* a, AccessA a_acc, int64_t str_a,
                    const float* b, AccessB b_acc, int64_t str_b,
                    Out* c, int64_t str_c, const std::vector<sycl::event>& deps,
                    Store store, DepthSlices slices)
                {
                    constexpr bool K_A_FAST =
                        GemmOperandTraits<AccessA>::K_VECTOR_FETCH && AColMajor;
                    constexpr bool K_B_FAST =
                        GemmOperandTraits<AccessB>::K_VECTOR_FETCH && BRowMajor;
                    constexpr int K_UNROLL =
                        (Shape::K_ITEM_ROWS * Shape::K_ITEM_COLS <= 16)
                            ? Shape::K_TILE_K
                            : ((!GemmOperandTraits<AccessA>::K_VECTOR_FETCH ||
                                !GemmOperandTraits<AccessB>::K_VECTOR_FETCH)
                                   ? 1
                                   : ((K_A_FAST && K_B_FAST) ? Shape::K_TILE_K
                                                             : ((K_A_FAST || K_B_FAST) ? 2 : 1)));
                    using Kernel = FastFloatTiledKernel<Shape, AccessA, AccessB, AColMajor,
                                                        BRowMajor, K_UNROLL, Out, Store>;
                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        sycl::local_accessor<sycl::vec<float, 4>, 1> tile_a(
                            sycl::range<1>(2 * static_cast<std::size_t>(Kernel::K_SA_FRAGS)), h);
                        sycl::local_accessor<sycl::vec<float, 4>, 1> tile_b(
                            sycl::range<1>(2 * static_cast<std::size_t>(Kernel::K_SB_FRAGS)), h);
                        h.parallel_for(sycl::nd_range<3>(global, local),
                                       Kernel{m, n, k, a, a_acc, str_a, b, b_acc, str_b, c, str_c,
                                              store, slices, tile_a, tile_b});
                    });
                }

                /**
                 * @brief Computes op(A) * op(B) by tiling both through local memory and hands each sum to a store.
                 * @tparam Shape A GemmTileShape of T; every geometry constant and the pipeline come from it.
                 * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col, sum)`, both forced inline.
                 * @pre The local allocation fits the device; the caller checks this before it calls.
                 * @param slices Cuts of whole K tiles; slice s of entry i writes c + i*str_c + s*c_stride.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_local_tiled_stored(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Store store, DepthSlices slices = DepthSlices{})
                {
                    using W = Accumulator<T>;
                    using Configuration = Shape;
                    using Pipeline = typename Configuration::Pipeline;
                    using Fetch = typename Configuration::Fetch;
                    constexpr int K_FRAGMENT = Configuration::K_FRAGMENT;
                    using Fragment = LocalFragment<T, K_FRAGMENT>;
                    using Element = typename Fragment::Element;

                    const Device::Profile& profile = Device::profile_for(queue);
                    SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY, Device::hosts_local_tile(
                                  profile,
                                  {Configuration::local_mem_bytes(),
                                   static_cast<std::size_t>(Configuration::K_WG_ITEMS)}),
                              "gemm_local_tiled_stored launched on a device that cannot host its local tile");

                    const int64_t m_groups = Indexing::group_count(m, Configuration::K_BLOCK_M);
                    const int64_t n_groups = Indexing::group_count(n, Configuration::K_BLOCK_N);

                    SB_ASSERT(K_BLAS_SEAM_KERNELS_LOG_CATEGORY,
                              slices.count == 1 || slices.depth % Configuration::K_TILE_K == 0,
                              "a depth slice must hold whole K tiles");

                    const sycl::range<3> global(
                        static_cast<std::size_t>(batch_size * slices.count),
                        static_cast<std::size_t>(m_groups * Configuration::K_WG_ROWS),
                        static_cast<std::size_t>(n_groups * Configuration::K_WG_COLS));
                    const sycl::range<3> local(
                        1, static_cast<std::size_t>(Configuration::K_WG_ROWS),
                        static_cast<std::size_t>(Configuration::K_WG_COLS));

                    // Each operand is staged along the axis its elements are adjacent on.
                    const StagePlan a_plan =
                        stage_plan<Configuration::K_BLOCK_M, Configuration::K_TILE_K>(
                            a, a_access, str_a);
                    const StagePlan b_plan =
                        stage_plan<Configuration::K_TILE_K, Configuration::K_BLOCK_N>(
                            b, b_access, str_b);

                    constexpr int K_STAGE_A_ELEMS =
                        Configuration::K_TILE_K * Configuration::K_TILE_A_LD;
                    constexpr int K_STAGE_B_ELEMS =
                        Configuration::K_TILE_K * Configuration::K_TILE_B_LD;
                    constexpr int K_STAGE_A_FRAGS = K_STAGE_A_ELEMS / K_FRAGMENT;
                    constexpr int K_STAGE_B_FRAGS = K_STAGE_B_ELEMS / K_FRAGMENT;
                    constexpr bool K_PREFETCHED =
                        std::is_same<Pipeline, GemmPrefetchedPipeline>::value;

                    constexpr bool K_A_VEC = GemmOperandTraits<AccessA>::K_VECTOR_FETCH;
                    constexpr bool K_B_VEC = GemmOperandTraits<AccessB>::K_VECTOR_FETCH;
                    constexpr bool K_FAST_FLOAT =
                        std::is_same<T, float>::value && K_PREFETCHED &&
                        (K_A_VEC || K_B_VEC) &&
                        Configuration::K_WG_ROWS == 16 && Configuration::K_WG_COLS == 16 &&
                        K_FRAGMENT == 4 &&
                        (Configuration::K_TILE_A_LD % 4 == 0) &&
                        (Configuration::K_TILE_B_LD % 4 == 0);

                    if constexpr (K_FAST_FLOAT)
                    {
                        const bool a_col = K_A_VEC ? a_plan.columns_contiguous : false;
                        const bool b_row = K_B_VEC ? !b_plan.columns_contiguous : false;
                        const bool a_ok = !K_A_VEC ||
                                          (a_plan.vector && (a_col ? (m % 4 == 0) : (k % 4 == 0)));
                        const bool b_ok = !K_B_VEC ||
                                          (b_plan.vector && (b_row ? (n % 4 == 0) : (k % 4 == 0)));
                        const bool fast_ok =
                            a_ok && b_ok &&
                            (slices.count == 1 || slices.depth % 4 == 0) &&
                            Device::hosts_local_tile(
                                profile,
                                {2 * Configuration::local_mem_bytes(),
                                 static_cast<std::size_t>(Configuration::K_WG_ITEMS)});
                        if (fast_ok)
                        {
                            if constexpr (K_A_VEC && K_B_VEC)
                            {
                                if (a_col && b_row)
                                    return launch_fast_float_tiled<Configuration, true, true>(
                                        queue, global, local, m, n, k, a, a_access, str_a, b,
                                        b_access, str_b, c, str_c, deps, store, slices);
                                if (a_col)
                                    return launch_fast_float_tiled<Configuration, true, false>(
                                        queue, global, local, m, n, k, a, a_access, str_a, b,
                                        b_access, str_b, c, str_c, deps, store, slices);
                                if (b_row)
                                    return launch_fast_float_tiled<Configuration, false, true>(
                                        queue, global, local, m, n, k, a, a_access, str_a, b,
                                        b_access, str_b, c, str_c, deps, store, slices);
                                return launch_fast_float_tiled<Configuration, false, false>(
                                    queue, global, local, m, n, k, a, a_access, str_a, b, b_access,
                                    str_b, c, str_c, deps, store, slices);
                            }
                            else if constexpr (K_B_VEC)
                            {
                                if (b_row)
                                    return launch_fast_float_tiled<Configuration, false, true>(
                                        queue, global, local, m, n, k, a, a_access, str_a, b,
                                        b_access, str_b, c, str_c, deps, store, slices);
                                return launch_fast_float_tiled<Configuration, false, false>(
                                    queue, global, local, m, n, k, a, a_access, str_a, b, b_access,
                                    str_b, c, str_c, deps, store, slices);
                            }
                            else
                            {
                                if (a_col)
                                    return launch_fast_float_tiled<Configuration, true, false>(
                                        queue, global, local, m, n, k, a, a_access, str_a, b,
                                        b_access, str_b, c, str_c, deps, store, slices);
                                return launch_fast_float_tiled<Configuration, false, false>(
                                    queue, global, local, m, n, k, a, a_access, str_a, b, b_access,
                                    str_b, c, str_c, deps, store, slices);
                            }
                        }
                    }

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);

                        // The A tile holds one row per K-step, so a fragment of rows is one load.
                        sycl::local_accessor<Element, 1> tile_a(
                            sycl::range<1>(static_cast<std::size_t>(K_STAGE_A_FRAGS)), h);
                        sycl::local_accessor<Element, 1> tile_b(
                            sycl::range<1>(static_cast<std::size_t>(K_STAGE_B_FRAGS)), h);

                        h.parallel_for(sycl::nd_range<3>(global, local),
                                       [=](sycl::nd_item<3> item)
                        {
                            // Only global offsets and strides are 64-bit; see modules/kernels/blas_seam_kernels/README.md.
                            const Indexing::SliceGroup owner = Indexing::slice_group(
                                static_cast<int64_t>(item.get_group(0)), slices.count);
                            const int64_t batch_id = owner.batch;
                            const Indexing::DepthRange depth =
                                Indexing::slice_depth_range(owner.slice, slices.depth, k);

                            // Swizzle CTA rasterization in 8-wide M-strips to boost L2 cache reuse.
                            const int64_t m_grps = static_cast<int64_t>(item.get_group_range(1));
                            const int64_t n_grps = static_cast<int64_t>(item.get_group_range(2));
                            const int64_t linear_g =
                                static_cast<int64_t>(item.get_group(1)) * n_grps +
                                static_cast<int64_t>(item.get_group(2));
                            constexpr int64_t K_SWIZZLE = 8;
                            const int64_t strip_blocks = K_SWIZZLE * n_grps;
                            const int64_t strip = linear_g / strip_blocks;
                            const int64_t m0_g = strip * K_SWIZZLE;
                            const int64_t strip_m =
                                (m_grps - m0_g < K_SWIZZLE) ? (m_grps - m0_g) : K_SWIZZLE;
                            const int64_t in_strip = linear_g - strip * strip_blocks;
                            const int64_t gm = m0_g + (in_strip % strip_m);
                            const int64_t gn = in_strip / strip_m;

                            const int64_t row0 =
                                Indexing::block_origin(gm, Configuration::K_BLOCK_M, 0);
                            const int64_t col0 =
                                Indexing::block_origin(gn, Configuration::K_BLOCK_N, 0);

                            // The test reads only group coordinates, so a whole group leaves before any barrier.
                            if (!store.wants(row0, Configuration::K_BLOCK_M, col0,
                                             Configuration::K_BLOCK_N))
                                return;

                            const int raw_row = static_cast<int>(item.get_local_id(1));
                            const int raw_col = static_cast<int>(item.get_local_id(2));
                            const int local_linear = static_cast<int>(Indexing::row_major_offset(
                                raw_row, Configuration::K_WG_COLS, raw_col));

                            int local_row = raw_row;
                            int local_col = raw_col;
                            if constexpr (Configuration::K_WG_ROWS == 16 &&
                                          Configuration::K_WG_COLS == 16)
                            {
                                const int warp = local_linear >> 5;
                                const int lane = local_linear & 31;
                                local_row = (warp >> 1) * 4 + (lane >> 3);
                                local_col = (warp & 1) * 8 + (lane & 7);
                            }

                            const T* A = a + batch_id * str_a;
                            const T* B = b + batch_id * str_b;

                            // Only C is __restrict__: a and b may alias; see modules/kernels/blas_seam_kernels/README.md.
                            Out* __restrict__ C =
                                c + batch_id * str_c + owner.slice * slices.c_stride;

                            W acc[Configuration::K_ITEM_ROWS][Configuration::K_ITEM_COLS];
                            SUSHIBLAS_INLINE_CALL clear_block<true>(acc);

                            using ShareA = StagedShare<T, Configuration::K_BLOCK_M,
                                                       Configuration::K_TILE_K,
                                                       Configuration::K_WG_ITEMS>;
                            using ShareB = StagedShare<T, Configuration::K_TILE_K,
                                                       Configuration::K_BLOCK_N,
                                                       Configuration::K_WG_ITEMS>;
                            ShareA share_a;
                            ShareB share_b;

                            const TileWriter<T, K_FRAGMENT, Configuration::K_TILE_A_LD, true,
                                             decltype(tile_a)>
                                write_a{tile_a, 0};
                            const TileWriter<T, K_FRAGMENT, Configuration::K_TILE_B_LD, false,
                                             decltype(tile_b)>
                                write_b{tile_b, 0};

                            if constexpr (K_PREFETCHED)
                            {
                                if (depth.begin < depth.end)
                                {
                                    fetch_block<Fetch>(share_a, local_linear, A, row0, depth.begin,
                                                       m, depth.end, a_access, a_plan);
                                    fetch_block<Fetch>(share_b, local_linear, B, depth.begin, col0,
                                                       depth.end, n, b_access, b_plan);
                                }
                            }

                            for (int64_t k0 = depth.begin; k0 < depth.end;
                                 k0 += Configuration::K_TILE_K)
                            {
                                if constexpr (!K_PREFETCHED)
                                {
                                    fetch_block<Fetch>(share_a, local_linear, A, row0, k0, m,
                                                       depth.end, a_access, a_plan);
                                    fetch_block<Fetch>(share_b, local_linear, B, k0, col0,
                                                       depth.end, n, b_access, b_plan);
                                }
                                deposit_block(write_a, share_a, local_linear, a_plan);
                                deposit_block(write_b, share_b, local_linear, b_plan);
                                sycl::group_barrier(item.get_group());

                                if constexpr (K_PREFETCHED)
                                {
                                    if (k0 + Configuration::K_TILE_K < depth.end)
                                    {
                                        fetch_block<Fetch>(share_a, local_linear, A, row0,
                                                           k0 + Configuration::K_TILE_K, m,
                                                           depth.end, a_access, a_plan);
                                        fetch_block<Fetch>(share_b, local_linear, B,
                                                           k0 + Configuration::K_TILE_K, col0,
                                                           depth.end, n, b_access, b_plan);
                                    }
                                }

                                #pragma unroll
                                for (int kk = 0; kk < Configuration::K_TILE_K; ++kk)
                                {
                                    T reg_a[Configuration::K_ITEM_ROWS];
                                    T reg_b[Configuration::K_ITEM_COLS];

                                    #pragma unroll
                                    for (int ii = 0; ii < Configuration::K_ITEM_ROWS;
                                         ii += K_FRAGMENT)
                                        Fragment::load(
                                            tile_a,
                                            static_cast<int>(Indexing::row_major_offset(
                                                kk, Configuration::K_TILE_A_LD,
                                                Indexing::fragment_coord(
                                                    local_row, ii, K_FRAGMENT,
                                                    Configuration::K_WG_ROWS))),
                                            reg_a + ii);
                                    #pragma unroll
                                    for (int jj = 0; jj < Configuration::K_ITEM_COLS;
                                         jj += K_FRAGMENT)
                                        Fragment::load(
                                            tile_b,
                                            static_cast<int>(Indexing::row_major_offset(
                                                kk, Configuration::K_TILE_B_LD,
                                                Indexing::fragment_coord(
                                                    local_col, jj, K_FRAGMENT,
                                                    Configuration::K_WG_COLS))),
                                            reg_b + jj);

                                    SUSHIBLAS_INLINE_CALL outer_product_add<true>(acc, reg_a,
                                                                                  reg_b);
                                }
                                sycl::group_barrier(item.get_group());
                            }

                            SUSHIBLAS_INLINE_CALL store_block<true, Configuration::K_ITEM_ROWS,
                                        Configuration::K_ITEM_COLS>(
                                store, C, m, n,
                                [&](int ii)
                                {
                                    return row0 + Indexing::fragment_coord(
                                        local_row, ii, K_FRAGMENT, Configuration::K_WG_ROWS);
                                },
                                [&](int jj)
                                {
                                    return col0 + Indexing::fragment_coord(
                                        local_col, jj, K_FRAGMENT, Configuration::K_WG_COLS);
                                },
                                [&](int ii, int jj) { return acc[ii][jj]; });
                        });
                    });
                }

                /**
                 * @brief Computes GEMM by tiling A and B through local memory, for devices with real scratchpad memory.
                 * @tparam Shape A GemmTileShape of T; every geometry constant and the pipeline come from it.
                 * @pre The local allocation fits the device; gemm checks this before it calls.
                 * @param c Must not overlap A or B; read only when beta is not exactly zero.
                 * @param slices Cuts of whole K tiles; slice s of entry i writes c + i*str_c + s*c_stride.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape = GemmTile<T, GemmTileRole::Balanced>,
                         typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] sycl::event gemm_local_tiled(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue, DepthSlices slices = DepthSlices{})
                {
                    return gemm_local_tiled_stored<T, Shape>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, GemmStore<T, Epilogue>(alpha, beta, c_access, epilogue),
                        slices);
                }

            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
