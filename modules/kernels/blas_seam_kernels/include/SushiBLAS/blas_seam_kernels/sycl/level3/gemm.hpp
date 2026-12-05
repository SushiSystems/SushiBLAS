/**************************************************************************/
/* gemm.hpp                                                               */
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
 * @file gemm.hpp
 * @brief Declares gemm and gemm_accessed, which select the SYCL GEMM kernel a product runs.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/arithmetic/complex_arithmetic.hpp>
#include <SushiBLAS/arithmetic/multiply_add.hpp>

#include <SushiBLAS/blas_seam_kernels/blas_seam_kernels_log_category.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_depth_split.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_joint_matrix.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_local_tiled.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_log.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_no_local.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Notes the tiled kernel variant for one shape and runs it.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename Shape, typename AccessA, typename AccessB,
                         typename Epilogue>
                [[nodiscard]] sycl::event launch_local_tiled(
                    sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmLocalTiled);

                    return gemm_local_tiled<T, Shape>(
                        queue, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);
                }

                /**
                 * @brief Launches the tiled GEMM with the shape one role compiles to for T.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T, typename AccessA, typename AccessB, typename Epilogue>
                [[nodiscard]] sycl::event gemm_local_tiled_as(
                    GemmTileRole role, sycl::queue& queue,
                    int64_t m, int64_t n, int64_t k,
                    T alpha, const T* a, AccessA a_access, int64_t str_a,
                    const T* b, AccessB b_access, int64_t str_b,
                    T beta, T* c, OperandAccess c_access, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps,
                    Epilogue epilogue)
                {
                    return visit_gemm_tile<T>(role, [&](auto tile)
                    {
                        return launch_local_tiled<T, typename decltype(tile)::Shape>(
                            queue, m, n, k, alpha, a, a_access, str_a, b, b_access, str_b,
                            beta, c, c_access, str_c, batch_size, deps, epilogue);
                    });
                }

                /**
                 * @brief Returns the DataType of an element type the tiled GEMM is compiled for.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename T>
                [[nodiscard]] inline constexpr Core::DataType gemm_tile_dtype() noexcept
                {
                    if constexpr (std::is_same<T, sycl::half>::value)
                        return Core::DataType::Half;
                    else if constexpr (std::is_same<T, double>::value)
                        return Core::DataType::Float64;
                    else if constexpr (std::is_same<T, std::complex<float>>::value)
                        return Core::DataType::Complex32;
                    else if constexpr (std::is_same<T, std::complex<double>>::value)
                        return Core::DataType::Complex64;
                    else
                        return Core::DataType::Float32;
                }

            } // namespace Detail

            /**
             * @brief Computes `C = Epilogue(alpha * X * Y + beta * C)` over access bricks, with the kernel selected.
             * @tparam AccessA Brick with `T at(const T*, int64_t, int64_t) const`; AccessB too.
             * @param beta Exactly zero skips reading C.
             * @param c Must not overlap a or b.
             * @param strategy The kernel to run; the default leaves the choice to the profile.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename AccessA, typename AccessB,
                     typename Epilogue = GemmIdentityEpilogue>
            [[nodiscard]] sycl::event gemm_accessed(sycl::queue& queue,
                            int64_t m, int64_t n, int64_t k,
                            T alpha, const T* a, AccessA a_access, int64_t str_a,
                            const T* b, AccessB b_access, int64_t str_b,
                            T beta, T* c, OperandAccess c_access, int64_t str_c,
                            int64_t batch_size, const std::vector<sycl::event>& deps,
                            Epilogue epilogue = Epilogue{},
                            GemmStrategy strategy = GemmStrategy::automatic())
            {
                using Balanced = GemmTile<T, GemmTileRole::Balanced>;

                const Device::Profile& profile = Device::profile_for(queue);

                if (strategy.kind == GemmStrategyKind::LocalTiled)
                    return Detail::gemm_local_tiled_as<T>(
                        strategy.role, queue, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);

                if (strategy.kind == GemmStrategyKind::NoLocal)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmNoLocal);

                    return Detail::gemm_no_local<T>(
                        queue, profile, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);
                }

                // HALF on two strided operands goes to the matrix units where they fit.
                if constexpr (std::is_same<T, sycl::half>::value &&
                              std::is_same<AccessA, OperandAccess>::value &&
                              std::is_same<AccessB, OperandAccess>::value)
                {
                    if (Detail::joint_matrix_fits(profile, m, n, k, a, a_access, str_a, b,
                                                  b_access, str_b))
                    {
                        Device::note_kernel_variant(Device::KernelVariant::GemmJointMatrix);
                        return gemm_joint_matrix(queue, m, n, k, alpha, a, a_access, str_a, b,
                                                 b_access, str_b, beta, c, c_access, str_c,
                                                 batch_size, deps, epilogue);
                    }
                }

                const Detail::DepthSplitPlan split = Detail::plan_depth_split<T>(
                    profile, m, n, k, batch_size, Detail::has_contiguous_rows(b_access),
                    gemm_tile_traits_of<T, GemmTileRole::Balanced>());
                if (split.width != 0)
                {
                    Device::note_kernel_variant(Device::KernelVariant::GemmDepthSplit);

                    return Detail::gemm_depth_split<T>(
                        queue, split, m, n, k,
                        alpha, a, a_access, str_a,
                        b, b_access, str_b,
                        beta, c, c_access, str_c,
                        batch_size, deps, epilogue);
                }

                // Every variant is instantiated here, whichever branch runs; see modules/kernels/blas_seam_kernels/README.md.
                if (profile.has_dedicated_local_memory)
                {
                    const GemmTileChoice choice = choose_gemm_tile(
                        profile, gemm_tile_traits<T>(),
                        GemmTileProduct{m, n, k, batch_size, Detail::gemm_tile_dtype<T>()},
                        Device::gemm_tile_pin());
                    Detail::process_gemm_fallback_log().warn_rejected_gemm_tile_pin(choice.pin);
                    Detail::process_gemm_fallback_log().state_applied_gemm_tile_pin(choice, m, n, k);

                    if (choice.role)
                        return Detail::gemm_local_tiled_as<T>(
                            *choice.role, queue, m, n, k,
                            alpha, a, a_access, str_a,
                            b, b_access, str_b,
                            beta, c, c_access, str_c,
                            batch_size, deps, epilogue);

                    Detail::process_gemm_fallback_log().warn_no_local_fallback(
                        profile, Balanced::local_mem_bytes(), Balanced::K_WG_ITEMS);
                }

                Device::note_kernel_variant(Device::KernelVariant::GemmNoLocal);

                return Detail::gemm_no_local<T>(
                    queue, profile, m, n, k,
                    alpha, a, a_access, str_a,
                    b, b_access, str_b,
                    beta, c, c_access, str_c,
                    batch_size, deps, epilogue);
            }

            /**
             * @brief Computes `C = Epilogue(alpha * op(A) * op(B) + beta * C)` with the kernel the profile selects.
             * @tparam Epilogue Functor `T operator()(T value, int64_t row, int64_t col) const`, applied before a store.
             * @param beta Exactly zero skips reading C.
             * @param c Must not overlap A or B.
             * @param strategy The kernel to run; the default leaves the choice to the profile.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename T, typename Epilogue = GemmIdentityEpilogue>
            [[nodiscard]] sycl::event gemm(sycl::queue& queue, Core::Layout layout,
                            Core::Transpose transA, Core::Transpose transB,
                            int64_t m, int64_t n, int64_t k,
                            T alpha, const T* a, int64_t lda, int64_t str_a,
                            const T* b, int64_t ldb, int64_t str_b,
                            T beta, T* c, int64_t ldc, int64_t str_c,
                            int64_t batch_size, const std::vector<sycl::event>& deps,
                            Epilogue epilogue = Epilogue{},
                            GemmStrategy strategy = GemmStrategy::automatic())
            {
                // C is never transposed in BLAS, so it only ever sees the layout.
                return gemm_accessed<T>(queue, m, n, k,
                                        alpha, a, operand_access(layout, transA, lda), str_a,
                                        b, operand_access(layout, transB, ldb), str_b,
                                        beta, c,
                                        operand_access(layout, Core::Transpose::NoTrans, ldc),
                                        str_c, batch_size, deps, epilogue, strategy);
            }

        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
