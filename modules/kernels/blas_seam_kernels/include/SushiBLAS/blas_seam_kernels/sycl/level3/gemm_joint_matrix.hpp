/**************************************************************************/
/* gemm_joint_matrix.hpp                                                  */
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
 * @file gemm_joint_matrix.hpp
 * @brief Declares the double-buffered shared-memory HALF GEMM kernel on Tensor Cores.
 * @author Mustafa Garip
 */

#pragma once

#include <vector>
#include <cstddef>
#include <cstdint>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>
#include <sycl/ext/oneapi/matrix/matrix.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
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
                using Kernels::GemmJointMatrixTile;

                /**
                 * @brief Holds double-buffered padded local memory for A (128x32) and B (32x64),
                 *        reused during epilogue write-back for FLOAT32 accumulator fragments.
                 */
                union alignas(GemmJointMatrixTile::K_ALIGNMENT) JointMatrixLocalStorage
                {
                    /** @brief One staged pair of A and B tiles in native layout (~15 KiB). */
                    struct Stage
                    {
                        sycl::half a[GemmJointMatrixTile::K_STAGE_A_ELEMS]; /**< Padded A tile. */
                        sycl::half b[GemmJointMatrixTile::K_STAGE_B_ELEMS]; /**< Padded B tile. */
                    };

                    /** @brief Two ping-pong stages (~30 KiB total). */
                    Stage stages[GemmJointMatrixTile::K_STAGES];

                    /** @brief One 16 x 16 FLOAT32 fragment per sub-group for write-back. */
                    float store[GemmJointMatrixTile::K_TOTAL_SUB_GROUPS]
                               [GemmJointMatrixTile::K_FRAGMENT * GemmJointMatrixTile::K_FRAGMENT];
                };

                /**
                 * @brief Holds 3-stage XOR-swizzled local memory (36 KiB) for Ampere mma.sync.
                 */
                struct alignas(GemmJointMatrixTile::K_ALIGNMENT) AmpereMmaStorage
                {
                    /** @brief Three cp.async pipeline stages (3 x 12 KiB = 36 KiB). */
                    static constexpr int K_STAGES = 3;

                    /** @brief One unpadded swizzled stage of A (128x32) and B (32x64). */
                    struct Stage
                    {
                        sycl::half a[GemmJointMatrixTile::K_BLOCK_M * GemmJointMatrixTile::K_TILE_K]; /**< Swizzled A tile. */
                        sycl::half b[GemmJointMatrixTile::K_TILE_K * GemmJointMatrixTile::K_BLOCK_N]; /**< Swizzled B tile. */
                    };

                    /** @brief Three pipeline stages. */
                    Stage stages[K_STAGES];
                };

                /** @brief Swizzles a 16-byte chunk index along a 32-half (64-byte) row to eliminate bank conflicts. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE inline constexpr int swizzle_chunk_32(
                    int row, int chunk8) noexcept
                {
                    return chunk8 ^ ((row >> 1) & 3);
                }

                /** @brief Swizzles a 16-byte chunk index along a 64- or 128-half row to eliminate bank conflicts. */
                [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE inline constexpr int swizzle_chunk_wide(
                    int row, int chunk8) noexcept
                {
                    return chunk8 ^ (row & 7);
                }

                /** @brief Loads four 8x8 half tiles from shared memory via Ampere ldmatrix.x4. */
                SUSHIBLAS_ALWAYS_INLINE inline void ldmatrix_x4(
                    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3,
                    const void* smem_ptr) noexcept
                {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 800)
                    asm volatile(
                        "{\n\t"
                        ".reg .u64 smem_off;\n\t"
                        "cvta.to.shared.u64 smem_off, %4;\n\t"
                        "ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [smem_off];\n\t"
                        "}\n"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "l"(smem_ptr));
#else
                    r0 = r1 = r2 = r3 = 0u;
                    (void)smem_ptr;
#endif
                }

                /** @brief Loads and transposes four 8x8 half tiles from shared memory via Ampere ldmatrix.x4.trans. */
                SUSHIBLAS_ALWAYS_INLINE inline void ldmatrix_x4_trans(
                    std::uint32_t& r0, std::uint32_t& r1, std::uint32_t& r2, std::uint32_t& r3,
                    const void* smem_ptr) noexcept
                {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 800)
                    asm volatile(
                        "{\n\t"
                        ".reg .u64 smem_off;\n\t"
                        "cvta.to.shared.u64 smem_off, %4;\n\t"
                        "ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0, %1, %2, %3}, [smem_off];\n\t"
                        "}\n"
                        : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3)
                        : "l"(smem_ptr));
#else
                    r0 = r1 = r2 = r3 = 0u;
                    (void)smem_ptr;
#endif
                }

                /** @brief Executes one Ampere m16n8k16 FP16-input FP32-accumulate Tensor Core MMA. */
                SUSHIBLAS_ALWAYS_INLINE inline void mma_m16n8k16_f32(
                    float& d0, float& d1, float& d2, float& d3,
                    std::uint32_t a0, std::uint32_t a1, std::uint32_t a2, std::uint32_t a3,
                    std::uint32_t b0, std::uint32_t b1) noexcept
                {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 800)
                    asm volatile(
                        "mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                        "{%0, %1, %2, %3}, {%4, %5, %6, %7}, {%8, %9}, {%0, %1, %2, %3};\n"
                        : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
                        : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
#else
                    (void)d0; (void)d1; (void)d2; (void)d3;
                    (void)a0; (void)a1; (void)a2; (void)a3;
                    (void)b0; (void)b1;
#endif
                }

                /** @brief Returns whether one HALF operand meets the fragment load's alignment rules. */
                [[nodiscard]] inline bool joint_matrix_operand(const sycl::half* p,
                                                               const OperandAccess& s,
                                                               int64_t stride_batch) noexcept
                {
                    using Tile = GemmJointMatrixTile;
                    const int64_t lead = Indexing::lead_stride(s.row, s.col);
                    return Indexing::strides_are_aligned(lead, Tile::K_LEAD_MULTIPLE, stride_batch,
                                                         Tile::K_FRAGMENT) &&
                           reinterpret_cast<std::uintptr_t>(p) % Tile::K_ALIGNMENT == 0;
                }

                /**
                 * @brief Returns whether a HALF product can run on gemm_joint_matrix.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                [[nodiscard]] inline bool joint_matrix_fits(const Device::Profile& profile,
                                                            int64_t m, int64_t n, int64_t k,
                                                            const sycl::half* a,
                                                            const OperandAccess& a_access,
                                                            int64_t str_a, const sycl::half* b,
                                                            const OperandAccess& b_access,
                                                            int64_t str_b) noexcept
                {
                    return joint_matrix_extents_fit(profile, m, n, k) &&
                           joint_matrix_operand(a, a_access, str_a) &&
                           joint_matrix_operand(b, b_access, str_b);
                }

                /**
                 * @brief Holds one double-buffered native-layout HALF GEMM on Tensor Cores (128x64x32).
                 * @tparam LayoutA Native storage layout of op(A) in global and shared memory.
                 * @tparam LayoutB Native storage layout of op(B) in global and shared memory.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<sycl::ext::oneapi::experimental::matrix::layout LayoutA,
                         sycl::ext::oneapi::experimental::matrix::layout LayoutB,
                         typename Out, typename Store>
                struct JointMatrixKernel
                {
                    int64_t m;               /**< Rows of C. */
                    int64_t n;               /**< Columns of C. */
                    int64_t k;               /**< The depth of the product. */
                    const sycl::half* a;     /**< The first element of A. */
                    OperandAccess a_access;  /**< How op(A) is read. */
                    int64_t str_a;           /**< The batch stride of A. */
                    const sycl::half* b;     /**< The first element of B. */
                    OperandAccess b_access;  /**< How op(B) is read. */
                    int64_t str_b;           /**< The batch stride of B. */
                    Out* c;                  /**< The first element of C. */
                    int64_t str_c;           /**< The batch stride of C. */
                    Store store;             /**< Takes each finished sum of C. */
                    DepthSlices slices;      /**< Optional K-slices summed into separate partials. */

                    /** @brief Loads A tile into XOR-swizzled shared memory asynchronously via cp.async. */
                    SUSHIBLAS_ALWAYS_INLINE static void cp_async_a_swizzled(
                        sycl::half* dst_a, const sycl::half* A, int64_t block_row0, int64_t k0,
                        int64_t m_lim, int64_t k_lim, const OperandAccess& a_acc, int tid) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_A_RM = (LayoutA == Matrix::layout::row_major);

                        #pragma unroll
                        for (int chunk = 0; chunk < 4; ++chunk)
                        {
                            const int vec_idx = tid + chunk * Tile::K_WG_ITEMS;
                            if constexpr (K_A_RM)
                            {
                                const int r = vec_idx >> 2;
                                const int c8 = vec_idx & 3;
                                const int c_sw = swizzle_chunk_32(r, c8);
                                const int64_t gr = block_row0 + r;
                                const int64_t gc = k0 + c8 * 8;
                                const bool ok = (gr < m_lim && gc < k_lim);
                                const sycl::half* src = ok ? (A + a_acc.index(gr, gc)) : A;
                                cp_async_16(dst_a + r * Tile::K_TILE_K + c_sw * 8, src, ok);
                            }
                            else
                            {
                                const int col_k = vec_idx >> 4;
                                const int r8 = vec_idx & 15;
                                const int r_sw = swizzle_chunk_wide(col_k, r8);
                                const int64_t gr = block_row0 + r8 * 8;
                                const int64_t gc = k0 + col_k;
                                const bool ok = (gr < m_lim && gc < k_lim);
                                const sycl::half* src = ok ? (A + a_acc.index(gr, gc)) : A;
                                cp_async_16(dst_a + col_k * Tile::K_BLOCK_M + r_sw * 8, src, ok);
                            }
                        }
                    }

                    /** @brief Loads B tile into XOR-swizzled shared memory asynchronously via cp.async. */
                    SUSHIBLAS_ALWAYS_INLINE static void cp_async_b_swizzled(
                        sycl::half* dst_b, const sycl::half* B, int64_t block_col0, int64_t k0,
                        int64_t k_lim, int64_t n_lim, const OperandAccess& b_acc, int tid) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_B_RM = (LayoutB == Matrix::layout::row_major);

                        #pragma unroll
                        for (int chunk = 0; chunk < 2; ++chunk)
                        {
                            const int vec_idx = tid + chunk * Tile::K_WG_ITEMS;
                            if constexpr (K_B_RM)
                            {
                                const int r_k = vec_idx >> 3;
                                const int c8 = vec_idx & 7;
                                const int c_sw = swizzle_chunk_wide(r_k, c8);
                                const int64_t gr = k0 + r_k;
                                const int64_t gc = block_col0 + c8 * 8;
                                const bool ok = (gr < k_lim && gc < n_lim);
                                const sycl::half* src = ok ? (B + b_acc.index(gr, gc)) : B;
                                cp_async_16(dst_b + r_k * Tile::K_BLOCK_N + c_sw * 8, src, ok);
                            }
                            else
                            {
                                const int c_n = vec_idx >> 2;
                                const int r8 = vec_idx & 3;
                                const int r_sw = swizzle_chunk_32(c_n, r8);
                                const int64_t gr = k0 + r8 * 8;
                                const int64_t gc = block_col0 + c_n;
                                const bool ok = (gr < k_lim && gc < n_lim);
                                const sycl::half* src = ok ? (B + b_acc.index(gr, gc)) : B;
                                cp_async_16(dst_b + c_n * Tile::K_TILE_K + r_sw * 8, src, ok);
                            }
                        }
                    }

                    /** @brief Loads one 16x16 A fragment for warp tile @p mi and K-half @p kh via ldmatrix.x4. */
                    SUSHIBLAS_ALWAYS_INLINE static void load_ampere_a(
                        const sycl::half* cur_a, int sg_row_off, int mi, int kh, int lane,
                        std::uint32_t (&fa)[4]) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_A_RM = (LayoutA == Matrix::layout::row_major);
                        if constexpr (K_A_RM)
                        {
                            const int r = sg_row_off + mi * Tile::K_FRAGMENT + (lane & 15);
                            const int c8 = kh * 2 + (lane >> 4);
                            const int c_sw = swizzle_chunk_32(r, c8);
                            ldmatrix_x4(fa[0], fa[1], fa[2], fa[3],
                                        cur_a + r * Tile::K_TILE_K + c_sw * 8);
                        }
                        else
                        {
                            const int k_r = kh * Tile::K_FRAGMENT + ((lane >> 4) * 8) + (lane & 7);
                            const int m8 = ((sg_row_off + mi * Tile::K_FRAGMENT) >> 3) +
                                           ((lane >> 3) & 1);
                            const int m_sw = swizzle_chunk_wide(k_r, m8);
                            ldmatrix_x4_trans(fa[0], fa[1], fa[2], fa[3],
                                              cur_a + k_r * Tile::K_BLOCK_M + m_sw * 8);
                        }
                    }

                    /** @brief Loads two adjacent 16x8 B fragments (16x16 total) for warp tile @p nj and K-half @p kh via ldmatrix.x4. */
                    SUSHIBLAS_ALWAYS_INLINE static void load_ampere_b_pair(
                        const sycl::half* cur_b, int sg_col_off, int nj, int kh, int lane,
                        std::uint32_t (&fb0)[2], std::uint32_t (&fb1)[2]) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_B_RM = (LayoutB == Matrix::layout::row_major);
                        if constexpr (K_B_RM)
                        {
                            const int k_r = kh * Tile::K_FRAGMENT + (lane & 15);
                            const int n8 = ((sg_col_off + nj * Tile::K_FRAGMENT) >> 3) +
                                           (lane >> 4);
                            const int n_sw = swizzle_chunk_wide(k_r, n8);
                            ldmatrix_x4_trans(fb0[0], fb0[1], fb1[0], fb1[1],
                                              cur_b + k_r * Tile::K_BLOCK_N + n_sw * 8);
                        }
                        else
                        {
                            const int n_r =
                                sg_col_off + nj * Tile::K_FRAGMENT + ((lane >> 4) * 8) + (lane & 7);
                            const int k8 = kh * 2 + ((lane >> 3) & 1);
                            const int k_sw = swizzle_chunk_32(n_r, k8);
                            ldmatrix_x4(fb0[0], fb0[1], fb1[0], fb1[1],
                                        cur_b + n_r * Tile::K_TILE_K + k_sw * 8);
                        }
                    }

                    /** @brief Prefetches A tile into registers for portable non-cp.async targets. */
                    SUSHIBLAS_ALWAYS_INLINE static void prefetch_a(
                        const sycl::half* A, int64_t block_row0, int64_t k0, int64_t m_lim,
                        int64_t k_lim, const OperandAccess& a_acc, int tid,
                        sycl::vec<std::uint32_t, 4> (&buf)[4]) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        using Vec4 = sycl::vec<std::uint32_t, 4>;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_A_RM = (LayoutA == Matrix::layout::row_major);

                        #pragma unroll
                        for (int chunk = 0; chunk < 4; ++chunk)
                        {
                            const int vec_idx = tid + chunk * Tile::K_WG_ITEMS;
                            if constexpr (K_A_RM)
                            {
                                const int r = vec_idx / 4;
                                const int c_base = (vec_idx % 4) * 8;
                                const int64_t gr = block_row0 + r;
                                const int64_t gc = k0 + c_base;
                                buf[chunk] = (gr < m_lim && gc < k_lim)
                                                 ? *reinterpret_cast<const Vec4*>(
                                                       A + a_acc.index(gr, gc))
                                                 : Vec4(0u);
                            }
                            else
                            {
                                const int col_k = vec_idx / 16;
                                const int r_base = (vec_idx % 16) * 8;
                                const int64_t gr = block_row0 + r_base;
                                const int64_t gc = k0 + col_k;
                                buf[chunk] = (gr < m_lim && gc < k_lim)
                                                 ? *reinterpret_cast<const Vec4*>(
                                                       A + a_acc.index(gr, gc))
                                                 : Vec4(0u);
                            }
                        }
                    }

                    /** @brief Deposits prefetched A registers into shared memory. */
                    SUSHIBLAS_ALWAYS_INLINE static void deposit_a(
                        sycl::half* dst_a, int tid,
                        const sycl::vec<std::uint32_t, 4> (&buf)[4]) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        using Vec4 = sycl::vec<std::uint32_t, 4>;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_A_RM = (LayoutA == Matrix::layout::row_major);
                        constexpr int K_A_LD = K_A_RM ? Tile::K_STAGE_A_RM_LD : Tile::K_STAGE_A_CM_LD;

                        #pragma unroll
                        for (int chunk = 0; chunk < 4; ++chunk)
                        {
                            const int vec_idx = tid + chunk * Tile::K_WG_ITEMS;
                            if constexpr (K_A_RM)
                            {
                                const int r = vec_idx / 4;
                                const int c_base = (vec_idx % 4) * 8;
                                *reinterpret_cast<Vec4*>(dst_a + r * K_A_LD + c_base) = buf[chunk];
                            }
                            else
                            {
                                const int col_k = vec_idx / 16;
                                const int r_base = (vec_idx % 16) * 8;
                                *reinterpret_cast<Vec4*>(dst_a + col_k * K_A_LD + r_base) =
                                    buf[chunk];
                            }
                        }
                    }

                    /** @brief Prefetches B tile into registers for portable non-cp.async targets. */
                    SUSHIBLAS_ALWAYS_INLINE static void prefetch_b(
                        const sycl::half* B, int64_t block_col0, int64_t k0, int64_t k_lim,
                        int64_t n_lim, const OperandAccess& b_acc, int tid,
                        sycl::vec<std::uint32_t, 4> (&buf)[2]) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        using Vec4 = sycl::vec<std::uint32_t, 4>;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_B_RM = (LayoutB == Matrix::layout::row_major);

                        #pragma unroll
                        for (int chunk = 0; chunk < 2; ++chunk)
                        {
                            const int vec_idx = tid + chunk * Tile::K_WG_ITEMS;
                            if constexpr (K_B_RM)
                            {
                                const int r_k = vec_idx / 8;
                                const int c_base = (vec_idx % 8) * 8;
                                const int64_t gr = k0 + r_k;
                                const int64_t gc = block_col0 + c_base;
                                buf[chunk] = (gr < k_lim && gc < n_lim)
                                                 ? *reinterpret_cast<const Vec4*>(
                                                       B + b_acc.index(gr, gc))
                                                 : Vec4(0u);
                            }
                            else
                            {
                                const int c_n = vec_idx / 4;
                                const int r_base = (vec_idx % 4) * 8;
                                const int64_t gr = k0 + r_base;
                                const int64_t gc = block_col0 + c_n;
                                buf[chunk] = (gr < k_lim && gc < n_lim)
                                                 ? *reinterpret_cast<const Vec4*>(
                                                       B + b_acc.index(gr, gc))
                                                 : Vec4(0u);
                            }
                        }
                    }

                    /** @brief Deposits prefetched B registers into shared memory. */
                    SUSHIBLAS_ALWAYS_INLINE static void deposit_b(
                        sycl::half* dst_b, int tid,
                        const sycl::vec<std::uint32_t, 4> (&buf)[2]) noexcept
                    {
                        using Tile = GemmJointMatrixTile;
                        using Vec4 = sycl::vec<std::uint32_t, 4>;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        constexpr bool K_B_RM = (LayoutB == Matrix::layout::row_major);
                        constexpr int K_B_LD = K_B_RM ? Tile::K_STAGE_B_RM_LD : Tile::K_STAGE_B_CM_LD;

                        #pragma unroll
                        for (int chunk = 0; chunk < 2; ++chunk)
                        {
                            const int vec_idx = tid + chunk * Tile::K_WG_ITEMS;
                            if constexpr (K_B_RM)
                            {
                                const int r_k = vec_idx / 8;
                                const int c_base = (vec_idx % 8) * 8;
                                *reinterpret_cast<Vec4*>(dst_b + r_k * K_B_LD + c_base) =
                                    buf[chunk];
                            }
                            else
                            {
                                const int c_n = vec_idx / 4;
                                const int r_base = (vec_idx % 4) * 8;
                                *reinterpret_cast<Vec4*>(dst_b + c_n * K_B_LD + r_base) =
                                    buf[chunk];
                            }
                        }
                    }

                    /**
                     * @brief Computes the 128 x 64 block of C owned by this work-group.
                     * @see modules/kernels/blas_seam_kernels/README.md
                     */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<3> item) const
                    {
#if defined(SYCL_EXT_ONEAPI_MATRIX) && (!defined(__SYCL_DEVICE_ONLY__) || defined(__NVPTX__))
                        using Tile = GemmJointMatrixTile;
                        namespace Matrix = sycl::ext::oneapi::experimental::matrix;
                        using W = Accumulator<sycl::half>;
                        using Vec4 = sycl::vec<std::uint32_t, 4>;
                        using sycl::access::address_space;
                        using sycl::access::decorated;
                        using FragmentA = Matrix::joint_matrix<sycl::sub_group, sycl::half,
                                                               Matrix::use::a, Tile::K_FRAGMENT,
                                                               Tile::K_FRAGMENT, LayoutA>;
                        using FragmentB = Matrix::joint_matrix<sycl::sub_group, sycl::half,
                                                               Matrix::use::b, Tile::K_FRAGMENT,
                                                               Tile::K_FRAGMENT, LayoutB>;
                        using FragmentC = Matrix::joint_matrix<sycl::sub_group, float,
                                                               Matrix::use::accumulator,
                                                               Tile::K_FRAGMENT,
                                                               Tile::K_FRAGMENT>;

                        constexpr bool K_A_ROW_MAJOR = (LayoutA == Matrix::layout::row_major);
                        constexpr bool K_B_ROW_MAJOR = (LayoutB == Matrix::layout::row_major);
                        constexpr int K_A_LD =
                            K_A_ROW_MAJOR ? Tile::K_STAGE_A_RM_LD : Tile::K_STAGE_A_CM_LD;
                        constexpr int K_B_LD =
                            K_B_ROW_MAJOR ? Tile::K_STAGE_B_RM_LD : Tile::K_STAGE_B_CM_LD;

                        const sycl::sub_group sg = item.get_sub_group();
                        const int sub = static_cast<int>(sg.get_group_linear_id());
                        const int lane = static_cast<int>(sg.get_local_linear_id());
                        const int tid = static_cast<int>(item.get_local_id(2));
                        const Indexing::SliceGroup owner = Indexing::slice_group(
                            static_cast<int64_t>(item.get_group(0)), slices.count);
                        const int64_t batch_id = owner.batch;
                        const Indexing::DepthRange depth =
                            Indexing::slice_depth_range(owner.slice, slices.depth, k);

                        // Swizzle CTA order in 8-wide M-strips so neighbouring SMs share L2 lines.
                        const int64_t m_groups = static_cast<int64_t>(item.get_group_range(1));
                        const int64_t n_groups = static_cast<int64_t>(item.get_group_range(2));
                        const int64_t linear_g =
                            static_cast<int64_t>(item.get_group(1)) * n_groups +
                            static_cast<int64_t>(item.get_group(2));
                        const int64_t sw = Tile::K_SWIZZLE;
                        const int64_t strip_blocks = sw * n_groups;
                        const int64_t strip = linear_g / strip_blocks;
                        const int64_t m0 = strip * sw;
                        const int64_t strip_m = (m_groups - m0 < sw) ? (m_groups - m0) : sw;
                        const int64_t in_strip = linear_g - strip * strip_blocks;
                        const int64_t gm = m0 + (in_strip % strip_m);
                        const int64_t gn = in_strip / strip_m;

                        const int64_t block_row0 = gm * Tile::K_BLOCK_M;
                        const int64_t block_col0 = gn * Tile::K_BLOCK_N;

                        if (!store.wants(block_row0, Tile::K_BLOCK_M, block_col0, Tile::K_BLOCK_N))
                            return;

                        const int sg_m = sub / Tile::K_SUB_GROUPS_N;
                        const int sg_n = sub % Tile::K_SUB_GROUPS_N;
                        const int sg_row_off = sg_m * Tile::K_SUB_BLOCK_M;
                        const int sg_col_off = sg_n * Tile::K_SUB_BLOCK_N;
                        const int64_t row0 = block_row0 + sg_row_off;
                        const int64_t col0 = block_col0 + sg_col_off;

                        const sycl::half* A = a + batch_id * str_a;
                        const sycl::half* B = b + batch_id * str_b;
                        Out* C = c + batch_id * str_c + owner.slice * slices.c_stride;

                        if constexpr (K_HAS_CP_ASYNC)
                        {
                            auto amp_shared = sycl::ext::oneapi::group_local_memory_for_overwrite<
                                AmpereMmaStorage>(item.get_group());

                            // 4 M-tiles (16 each) x 4 N-tiles (8 each) x 4 floats = 64 float regs.
                            float acc[4][4][4];
                            #pragma unroll
                            for (int mi = 0; mi < 4; ++mi)
                                #pragma unroll
                                for (int ni = 0; ni < 4; ++ni)
                                {
                                    acc[mi][ni][0] = 0.0f;
                                    acc[mi][ni][1] = 0.0f;
                                    acc[mi][ni][2] = 0.0f;
                                    acc[mi][ni][3] = 0.0f;
                                }

                            if (depth.begin < depth.end)
                            {
                                cp_async_a_swizzled(amp_shared.get_raw()->stages[0].a, A,
                                                    block_row0, depth.begin, m, depth.end,
                                                    a_access, tid);
                                cp_async_b_swizzled(amp_shared.get_raw()->stages[0].b, B,
                                                    block_col0, depth.begin, depth.end, n,
                                                    b_access, tid);
                                cp_async_commit();

                                if (depth.begin + Tile::K_TILE_K < depth.end)
                                {
                                    cp_async_a_swizzled(amp_shared.get_raw()->stages[1].a, A,
                                                        block_row0, depth.begin + Tile::K_TILE_K, m,
                                                        depth.end, a_access, tid);
                                    cp_async_b_swizzled(amp_shared.get_raw()->stages[1].b, B,
                                                        block_col0, depth.begin + Tile::K_TILE_K,
                                                        depth.end, n, b_access, tid);
                                }
                                cp_async_commit();

                                cp_async_wait<1>();
                                sycl::group_barrier(item.get_group());
                            }

                            int read_stage = 0;
                            int write_stage = 2;
                            for (int64_t k0 = depth.begin; k0 < depth.end; k0 += Tile::K_TILE_K)
                            {
                                const int64_t prefetch_k0 = k0 + 2 * Tile::K_TILE_K;
                                if (prefetch_k0 < depth.end)
                                {
                                    cp_async_a_swizzled(
                                        amp_shared.get_raw()->stages[write_stage].a, A, block_row0,
                                        prefetch_k0, m, depth.end, a_access, tid);
                                    cp_async_b_swizzled(
                                        amp_shared.get_raw()->stages[write_stage].b, B, block_col0,
                                        prefetch_k0, depth.end, n, b_access, tid);
                                    cp_async_commit();
                                }
                                else if (k0 + Tile::K_TILE_K < depth.end)
                                {
                                    cp_async_commit();
                                }

                                const sycl::half* cur_a = amp_shared.get_raw()->stages[read_stage].a;
                                const sycl::half* cur_b = amp_shared.get_raw()->stages[read_stage].b;

                                std::uint32_t fb[4][2];
                                std::uint32_t fa[2][4];

                                // K-half 0 (k0 .. k0 + 15): overlap ldmatrix(mi+1) with 4 HMMA(mi).
                                load_ampere_b_pair(cur_b, sg_col_off, 0, 0, lane, fb[0], fb[1]);
                                load_ampere_b_pair(cur_b, sg_col_off, 1, 0, lane, fb[2], fb[3]);
                                load_ampere_a(cur_a, sg_row_off, 0, 0, lane, fa[0]);

                                #pragma unroll
                                for (int mi = 0; mi < 4; ++mi)
                                {
                                    if (mi + 1 < 4)
                                        load_ampere_a(cur_a, sg_row_off, mi + 1, 0, lane,
                                                      fa[(mi + 1) & 1]);
                                    const std::uint32_t* f = fa[mi & 1];
                                    #pragma unroll
                                    for (int ni = 0; ni < 4; ++ni)
                                        mma_m16n8k16_f32(acc[mi][ni][0], acc[mi][ni][1],
                                                         acc[mi][ni][2], acc[mi][ni][3],
                                                         f[0], f[1], f[2], f[3],
                                                         fb[ni][0], fb[ni][1]);
                                }

                                // K-half 1 (k0 + 16 .. k0 + 31).
                                if (k0 + Tile::K_FRAGMENT < depth.end)
                                {
                                    load_ampere_b_pair(cur_b, sg_col_off, 0, 1, lane, fb[0], fb[1]);
                                    load_ampere_b_pair(cur_b, sg_col_off, 1, 1, lane, fb[2], fb[3]);
                                    load_ampere_a(cur_a, sg_row_off, 0, 1, lane, fa[0]);

                                    #pragma unroll
                                    for (int mi = 0; mi < 4; ++mi)
                                    {
                                        if (mi + 1 < 4)
                                            load_ampere_a(cur_a, sg_row_off, mi + 1, 1, lane,
                                                          fa[(mi + 1) & 1]);
                                        const std::uint32_t* f = fa[mi & 1];
                                        #pragma unroll
                                        for (int ni = 0; ni < 4; ++ni)
                                            mma_m16n8k16_f32(acc[mi][ni][0], acc[mi][ni][1],
                                                             acc[mi][ni][2], acc[mi][ni][3],
                                                             f[0], f[1], f[2], f[3],
                                                             fb[ni][0], fb[ni][1]);
                                    }
                                }

                                if (k0 + Tile::K_TILE_K < depth.end)
                                {
                                    cp_async_wait<1>();
                                    sycl::group_barrier(item.get_group());
                                    read_stage = (read_stage == 2) ? 0 : (read_stage + 1);
                                    write_stage = (write_stage == 2) ? 0 : (write_stage + 1);
                                }
                                else
                                {
                                    cp_async_wait<0>();
                                }
                            }

                            // Direct register-to-Store epilogue matching mma.sync.m16n8k16 layout.
                            const int group_id = lane >> 2;
                            const int tid4 = lane & 3;
                            #pragma unroll
                            for (int mi = 0; mi < 4; ++mi)
                            {
                                const int64_t r0 = row0 + mi * Tile::K_FRAGMENT + group_id;
                                const int64_t r1 = r0 + 8;
                                const bool r0_ok = (r0 < m);
                                const bool r1_ok = (r1 < m);
                                #pragma unroll
                                for (int ni = 0; ni < 4; ++ni)
                                {
                                    const int64_t c0 = col0 + ni * 8 + tid4 * 2;
                                    const int64_t c1 = c0 + 1;
                                    if (r0_ok && c0 < n)
                                        store(C, r0, c0, W(acc[mi][ni][0]));
                                    if (r0_ok && c1 < n)
                                        store(C, r0, c1, W(acc[mi][ni][1]));
                                    if (r1_ok && c0 < n)
                                        store(C, r1, c0, W(acc[mi][ni][2]));
                                    if (r1_ok && c1 < n)
                                        store(C, r1, c1, W(acc[mi][ni][3]));
                                }
                            }
                        }
                        else
                        {
                            bool row_inside[Tile::K_FRAGMENTS_M];
                            bool col_inside[Tile::K_FRAGMENTS_N];
                            #pragma unroll
                            for (int i = 0; i < Tile::K_FRAGMENTS_M; ++i)
                                row_inside[i] =
                                    Indexing::fragment_inside(row0, i, Tile::K_FRAGMENT, m);
                            #pragma unroll
                            for (int j = 0; j < Tile::K_FRAGMENTS_N; ++j)
                                col_inside[j] =
                                    Indexing::fragment_inside(col0, j, Tile::K_FRAGMENT, n);

                            FragmentC acc[Tile::K_FRAGMENTS_M][Tile::K_FRAGMENTS_N];
                            #pragma unroll
                            for (int i = 0; i < Tile::K_FRAGMENTS_M; ++i)
                                #pragma unroll
                                for (int j = 0; j < Tile::K_FRAGMENTS_N; ++j)
                                    Matrix::joint_matrix_fill(sg, acc[i][j], 0.0f);

                            auto shared = sycl::ext::oneapi::group_local_memory_for_overwrite<
                                JointMatrixLocalStorage>(item.get_group());

                            Vec4 reg_a[4];
                            Vec4 reg_b[2];
                            if (depth.begin < depth.end)
                            {
                                prefetch_a(A, block_row0, depth.begin, m, depth.end, a_access, tid,
                                           reg_a);
                                prefetch_b(B, block_col0, depth.begin, depth.end, n, b_access, tid,
                                           reg_b);
                                deposit_a(shared.get_raw()->stages[0].a, tid, reg_a);
                                deposit_b(shared.get_raw()->stages[0].b, tid, reg_b);
                                sycl::group_barrier(item.get_group());
                            }

                            int stage = 0;
                            for (int64_t k0 = depth.begin; k0 < depth.end; k0 += Tile::K_TILE_K)
                            {
                                const int64_t next_k0 = k0 + Tile::K_TILE_K;
                                const bool has_next = (next_k0 < depth.end);
                                if (has_next)
                                {
                                    prefetch_a(A, block_row0, next_k0, m, depth.end, a_access, tid,
                                               reg_a);
                                    prefetch_b(B, block_col0, next_k0, depth.end, n, b_access, tid,
                                               reg_b);
                                }

                                const sycl::half* cur_a = shared.get_raw()->stages[stage].a;
                                const sycl::half* cur_b = shared.get_raw()->stages[stage].b;

                                #pragma unroll
                                for (int kk = 0; kk < Tile::K_TILE_K; kk += Tile::K_FRAGMENT)
                                {
                                    if (k0 + kk >= depth.end)
                                        break;

                                    FragmentB fb[Tile::K_FRAGMENTS_N];
                                    #pragma unroll
                                    for (int j = 0; j < Tile::K_FRAGMENTS_N; ++j)
                                    {
                                        const int b_off = K_B_ROW_MAJOR
                                            ? (kk * K_B_LD + sg_col_off + j * Tile::K_FRAGMENT)
                                            : ((sg_col_off + j * Tile::K_FRAGMENT) * K_B_LD + kk);
                                        Matrix::joint_matrix_load(
                                            sg, fb[j],
                                            sycl::address_space_cast<address_space::local_space,
                                                                     decorated::no>(cur_b + b_off),
                                            static_cast<std::size_t>(K_B_LD));
                                    }

                                    #pragma unroll
                                    for (int i = 0; i < Tile::K_FRAGMENTS_M; ++i)
                                    {
                                        FragmentA fa;
                                        const int a_off = K_A_ROW_MAJOR
                                            ? ((sg_row_off + i * Tile::K_FRAGMENT) * K_A_LD + kk)
                                            : (kk * K_A_LD + sg_row_off + i * Tile::K_FRAGMENT);
                                        Matrix::joint_matrix_load(
                                            sg, fa,
                                            sycl::address_space_cast<address_space::local_space,
                                                                     decorated::no>(cur_a + a_off),
                                            static_cast<std::size_t>(K_A_LD));

                                        #pragma unroll
                                        for (int j = 0; j < Tile::K_FRAGMENTS_N; ++j)
                                            Matrix::joint_matrix_mad(sg, acc[i][j], fa, fb[j],
                                                                     acc[i][j]);
                                    }
                                }

                                if (has_next)
                                {
                                    stage ^= 1;
                                    deposit_a(shared.get_raw()->stages[stage].a, tid, reg_a);
                                    deposit_b(shared.get_raw()->stages[stage].b, tid, reg_b);
                                    sycl::group_barrier(item.get_group());
                                }
                            }

                            // Ensure every warp finished reading stages before reusing storage for store.
                            sycl::group_barrier(item.get_group());

                            float* slot = shared.get_raw()->store[sub];
                            constexpr int K_FRAGMENT_ELEMENTS =
                                Tile::K_FRAGMENT * Tile::K_FRAGMENT;

                            // Unrolling keeps acc[i][j] fully promoted in registers with zero local spills.
                            #pragma unroll
                            for (int i = 0; i < Tile::K_FRAGMENTS_M; ++i)
                                #pragma unroll
                                for (int j = 0; j < Tile::K_FRAGMENTS_N; ++j)
                                {
                                    if (!row_inside[i] || !col_inside[j])
                                        continue;

                                    Matrix::joint_matrix_store(
                                        sg, acc[i][j],
                                        sycl::address_space_cast<address_space::local_space,
                                                                 decorated::no>(slot),
                                        Tile::K_FRAGMENT, Matrix::layout::row_major);
                                    sycl::group_barrier(sg);

                                    #pragma unroll
                                    for (int e = lane; e < K_FRAGMENT_ELEMENTS;
                                         e += Tile::K_SUB_GROUP)
                                    {
                                        const Indexing::GridCoord inside =
                                            Indexing::fragment_element(e, Tile::K_FRAGMENT);
                                        const int64_t row =
                                            Indexing::lattice_coord(row0, i, Tile::K_FRAGMENT) +
                                            inside.row;
                                        const int64_t col =
                                            Indexing::lattice_coord(col0, j, Tile::K_FRAGMENT) +
                                            inside.col;
                                        store(C, row, col, W(slot[e]));
                                    }
                                    sycl::group_barrier(sg);
                                }
                        }
#else
                        (void)item;
#endif
                    }
                };

                /** @brief Launches JointMatrixKernel with compile-time operand layouts. */
                template<sycl::ext::oneapi::experimental::matrix::layout LayoutA,
                         sycl::ext::oneapi::experimental::matrix::layout LayoutB,
                         typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_joint_matrix_as(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k,
                    const sycl::half* a, OperandAccess a_access, int64_t str_a,
                    const sycl::half* b, OperandAccess b_access, int64_t str_b,
                    Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store,
                    DepthSlices slices = DepthSlices{})
                {
                    using Tile = Kernels::GemmJointMatrixTile;

                    const int64_t m_groups = Indexing::ceil_div(m, Tile::K_BLOCK_M);
                    const int64_t n_groups = Indexing::ceil_div(n, Tile::K_BLOCK_N);
                    const sycl::range<3> global(static_cast<std::size_t>(batch_size * slices.count),
                                                static_cast<std::size_t>(m_groups),
                                                static_cast<std::size_t>(n_groups) *
                                                    Tile::K_WG_ITEMS);
                    const sycl::range<3> local(1, 1, Tile::K_WG_ITEMS);

                    const JointMatrixKernel<LayoutA, LayoutB, Out, Store> kernel{
                        m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c, store, slices};

                    return queue.submit([&](sycl::handler& h)
                    {
                        h.depends_on(deps);
                        h.parallel_for(sycl::nd_range<3>(global, local), kernel);
                    });
                }
            } // namespace Detail

            /**
             * @brief Computes op(A) * op(B) in HALF on the matrix units, accumulating in FLOAT32,
             *        and hands each sum to a store.
             * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col, sum)`.
             * @pre Detail::joint_matrix_fits holds for the product.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename Out, typename Store>
            [[nodiscard]] sycl::event gemm_joint_matrix_stored(
                sycl::queue& queue, int64_t m, int64_t n, int64_t k,
                const sycl::half* a, OperandAccess a_access, int64_t str_a,
                const sycl::half* b, OperandAccess b_access, int64_t str_b,
                Out* c, int64_t str_c,
                int64_t batch_size, const std::vector<sycl::event>& deps, Store store,
                Detail::DepthSlices slices = Detail::DepthSlices{})
            {
                using sycl::ext::oneapi::experimental::matrix::layout;

                const bool a_rows = (a_access.col == 1);
                const bool b_rows = (b_access.col == 1);
                if (a_rows && b_rows)
                    return Detail::gemm_joint_matrix_as<layout::row_major, layout::row_major>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, store, slices);
                if (a_rows)
                    return Detail::gemm_joint_matrix_as<layout::row_major, layout::col_major>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, store, slices);
                if (b_rows)
                    return Detail::gemm_joint_matrix_as<layout::col_major, layout::row_major>(
                        queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                        batch_size, deps, store, slices);
                return Detail::gemm_joint_matrix_as<layout::col_major, layout::col_major>(
                    queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                    batch_size, deps, store, slices);
            }

            /**
             * @brief Computes `C = Epilogue(alpha * op(A) * op(B) + beta * C)` in HALF on the
             *        matrix units, accumulating in FLOAT32 and rounding once.
             * @pre Detail::joint_matrix_fits holds for the product.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename Epilogue>
            [[nodiscard]] sycl::event gemm_joint_matrix(
                sycl::queue& queue, int64_t m, int64_t n, int64_t k,
                sycl::half alpha, const sycl::half* a, OperandAccess a_access, int64_t str_a,
                const sycl::half* b, OperandAccess b_access, int64_t str_b,
                sycl::half beta, sycl::half* c, OperandAccess c_access, int64_t str_c,
                int64_t batch_size, const std::vector<sycl::event>& deps, Epilogue epilogue)
            {
                return gemm_joint_matrix_stored(
                    queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c, batch_size,
                    deps, Detail::GemmStore<sycl::half, Epilogue>(alpha, beta, c_access, epilogue));
            }
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
