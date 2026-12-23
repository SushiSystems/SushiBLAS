/**************************************************************************/
/* nvptx_cp_async.hpp                                                     */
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
 * @file nvptx_cp_async.hpp
 * @brief Declares the asynchronous global-to-shared copies of NVIDIA sm_80 and newer.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/NVIDIA_AMD_KERNELS.md
 */

#pragma once

#include <cstdint>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/device_pass.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Holds whether the pass has cp.async: an NVPTX pass for sm_80 or newer. */
                inline constexpr bool K_HAS_CP_ASYNC = K_PASS_CUDA_ARCH >= 800;

                /**
                 * @brief Issues one 16-byte asynchronous global-to-shared copy on SM 8.0+ that
                 *        reads the first @p src_bytes and zero-fills the rest of the destination.
                 * @pre @p dst_smem and @p src_gmem are 16-byte aligned; @p src_bytes is at most 16.
                 */
                SUSHIBLAS_ALWAYS_INLINE inline void cp_async_16_bytes(
                    void* dst_smem, const void* src_gmem, std::uint32_t src_bytes) noexcept
                {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 800)
                    asm volatile(
                        "{\n\t"
                        ".reg .u64 smem_off;\n\t"
                        ".reg .u64 gmem_off;\n\t"
                        "cvta.to.shared.u64 smem_off, %0;\n\t"
                        "cvta.to.global.u64 gmem_off, %1;\n\t"
                        "cp.async.cg.shared.global [smem_off], [gmem_off], 16, %2;\n\t"
                        "}\n"
                        :
                        : "l"(dst_smem), "l"(src_gmem), "r"(src_bytes)
                        : "memory");
#else
                    (void)dst_smem;
                    (void)src_gmem;
                    (void)src_bytes;
#endif
                }

                /**
                 * @brief Issues one 16-byte asynchronous global-to-shared copy on SM 8.0+,
                 *        zero-filling the shared destination when @p in_bounds is false.
                 * @pre @p dst_smem and @p src_gmem are 16-byte aligned.
                 */
                SUSHIBLAS_ALWAYS_INLINE inline void cp_async_16(
                    void* dst_smem, const void* src_gmem, bool in_bounds) noexcept
                {
                    cp_async_16_bytes(dst_smem, src_gmem, in_bounds ? 16u : 0u);
                }

                /**
                 * @brief Issues one asynchronous global-to-shared copy of Bytes, 4 or 8, through L1
                 *        on SM 8.0+, zero-filling the destination when @p in_bounds is false.
                 * @pre @p dst_smem and @p src_gmem are Bytes-aligned.
                 */
                template<int Bytes>
                SUSHIBLAS_ALWAYS_INLINE inline void cp_async_bytes(
                    void* dst_smem, const void* src_gmem, bool in_bounds) noexcept
                {
                    static_assert(Bytes == 4 || Bytes == 8, "cp.async.ca copies 4 or 8 bytes here");
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 800)
                    const std::uint32_t src_bytes = in_bounds ? static_cast<std::uint32_t>(Bytes)
                                                              : 0u;
                    if constexpr (Bytes == 8)
                        asm volatile(
                            "{\n\t"
                            ".reg .u64 smem_off;\n\t"
                            ".reg .u64 gmem_off;\n\t"
                            "cvta.to.shared.u64 smem_off, %0;\n\t"
                            "cvta.to.global.u64 gmem_off, %1;\n\t"
                            "cp.async.ca.shared.global [smem_off], [gmem_off], 8, %2;\n\t"
                            "}\n"
                            :
                            : "l"(dst_smem), "l"(src_gmem), "r"(src_bytes)
                            : "memory");
                    else
                        asm volatile(
                            "{\n\t"
                            ".reg .u64 smem_off;\n\t"
                            ".reg .u64 gmem_off;\n\t"
                            "cvta.to.shared.u64 smem_off, %0;\n\t"
                            "cvta.to.global.u64 gmem_off, %1;\n\t"
                            "cp.async.ca.shared.global [smem_off], [gmem_off], 4, %2;\n\t"
                            "}\n"
                            :
                            : "l"(dst_smem), "l"(src_gmem), "r"(src_bytes)
                            : "memory");
#else
                    (void)dst_smem;
                    (void)src_gmem;
                    (void)in_bounds;
#endif
                }

                /** @brief Commits the cp.async instructions issued so far into one wait group. */
                SUSHIBLAS_ALWAYS_INLINE inline void cp_async_commit() noexcept
                {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 800)
                    asm volatile("cp.async.commit_group;\n" ::: "memory");
#endif
                }

                /** @brief Waits until at most @p N committed cp.async groups remain in flight. */
                template<int N>
                SUSHIBLAS_ALWAYS_INLINE inline void cp_async_wait() noexcept
                {
#if defined(__SYCL_DEVICE_ONLY__) && defined(__NVPTX__) && defined(__SYCL_CUDA_ARCH__) && \
    (__SYCL_CUDA_ARCH__ >= 800)
                    if constexpr (N == 0)
                        asm volatile("cp.async.wait_group 0;\n" ::: "memory");
                    else if constexpr (N == 1)
                        asm volatile("cp.async.wait_group 1;\n" ::: "memory");
                    else
                        asm volatile("cp.async.wait_all;\n" ::: "memory");
#endif
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
