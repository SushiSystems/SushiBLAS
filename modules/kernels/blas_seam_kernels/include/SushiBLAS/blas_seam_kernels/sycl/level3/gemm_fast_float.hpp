/**************************************************************************/
/* gemm_fast_float.hpp                                                    */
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
 * @file gemm_fast_float.hpp
 * @brief Declares the FLOAT32 products the double-buffered tile kernel runs.
 * @author Mustafa Garip
 * @see modules/kernels/blas_seam_kernels/README.md
 */

#pragma once

#include <cstdint>
#include <type_traits>
#include <utility>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_runs.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_staging.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tensor_float_kernel.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_kernel.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/tiled_launch.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/simt_inner_product.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/tiled_operand_stage.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Returns whether the fast kernel reads an operand four elements a load. */
                template<typename Access>
                [[nodiscard]] constexpr bool reads_in_runs() noexcept
                {
                    return GemmOperandTraits<Access>::K_RUNS != OperandRuns::None;
                }

                /** @brief Returns whether the fast FLOAT32 kernel compiles for a shape of T. */
                template<typename T, typename Shape, typename AccessA, typename AccessB>
                [[nodiscard]] constexpr bool runs_fast_float() noexcept
                {
                    return std::is_same<T, float>::value && Shape::K_FAST_FLOAT &&
                           (reads_in_runs<AccessA>() || reads_in_runs<AccessB>());
                }

                /** @brief Holds the layouts and load widths the fast kernel stages with. */
                struct FastFloatStaging
                {
                    bool a_col = false; /**< A is staged from contiguous columns. */
                    bool b_row = false; /**< B is staged from contiguous rows. */
                    int a_width = 1;    /**< Floats one staging load of A reads. */
                    int b_width = 1;    /**< Floats one staging load of B reads. */
                };

                /** @brief Returns how the fast kernel stages A and B of an m x n x k product. */
                template<typename Shape, typename AccessA, typename AccessB>
                [[nodiscard]] FastFloatStaging fast_float_staging(
                    const float* a, const AccessA& a_access, int64_t str_a, const float* b,
                    const AccessB& b_access, int64_t str_b, int64_t m, int64_t n, int64_t k)
                {
                    const StagePlan a_plan =
                        stage_plan<Shape::K_BLOCK_M, Shape::K_TILE_K>(a, a_access, str_a);
                    const StagePlan b_plan =
                        stage_plan<Shape::K_TILE_K, Shape::K_BLOCK_N>(b, b_access, str_b);
                    FastFloatStaging staging;
                    staging.a_col = reads_in_runs<AccessA>() && a_plan.columns_contiguous;
                    staging.b_row = reads_in_runs<AccessB>() && !b_plan.columns_contiguous;
                    // A load lies wholly inside or past the edge, so its first float decides.
                    staging.a_width = GemmOperandTraits<AccessA>::vector_stage_width(
                        a, a_access, str_a, staging.a_col ? m : k);
                    staging.b_width = GemmOperandTraits<AccessB>::vector_stage_width(
                        b, b_access, str_b, staging.b_row ? n : k);
                    return staging;
                }

                /** @brief Returns the K-steps the fast kernel unrolls for these layouts. */
                template<typename Shape, bool AColMajor, bool BRowMajor, typename AccessA,
                         typename AccessB>
                [[nodiscard]] constexpr int fast_float_unroll() noexcept
                {
                    constexpr bool K_A_RUNS = reads_in_runs<AccessA>();
                    constexpr bool K_B_RUNS = reads_in_runs<AccessB>();
                    constexpr bool K_A_FAST = K_A_RUNS && AColMajor;
                    constexpr bool K_B_FAST = K_B_RUNS && BRowMajor;
                    if constexpr (Shape::K_ITEM_ROWS * Shape::K_ITEM_COLS <= 16)
                        return Shape::K_TILE_K;
                    else if constexpr (!K_A_RUNS || !K_B_RUNS)
                        return 1;
                    else if constexpr (K_A_FAST && K_B_FAST)
                        return Shape::K_TILE_K;
                    else
                        return (K_A_FAST || K_B_FAST) ? 2 : 1;
                }

                /** @brief Names the staging of one operand; EdgeRuns, its edge is contiguous. */
                template<typename Access, bool EdgeRuns, bool FullWidth>
                using FastFloatOperandStaging = typename FloatOperandStaging<
                    Access, GemmOperandTraits<Access>::K_RUNS,
                    EdgeRuns ? TileOrder::EdgeContiguous : TileOrder::DepthContiguous,
                    FullWidth>::Type;

                /** @brief Names the access of the transpose, which reads op(B) as (column, k). */
                template<typename Access>
                using TransposedAccess =
                    std::decay_t<decltype(std::declval<const Access&>().transposed())>;

                /** @brief Names the fast kernel for a shape, layouts, load width and store. */
                template<typename Shape, bool AColMajor, bool BRowMajor, bool FullWidth,
                         typename AccessA, typename AccessB, typename Out, typename Store>
                using FastFloatKernelOf =
                    TiledKernel<Shape, FastFloatOperandStaging<AccessA, AColMajor, FullWidth>,
                                FastFloatOperandStaging<TransposedAccess<AccessB>, BRowMajor,
                                                        FullWidth>,
                                FmaInnerProduct,
                                fast_float_unroll<Shape, AColMajor, BRowMajor, AccessA, AccessB>(),
                                Out, Store>;

                /** @brief Returns whether every operand read in runs stages 4 floats a load. */
                template<typename AccessA, typename AccessB>
                [[nodiscard]] constexpr bool stages_full_width(int a_width, int b_width) noexcept
                {
                    return (!reads_in_runs<AccessA>() || a_width == 4) &&
                           (!reads_in_runs<AccessB>() || b_width == 4);
                }

                /**
                 * @brief Calls @p visit with whether an operand is staged from runs along its
                 *        edge, as a compile-time constant.
                 * @tparam Edge The runs that lie along the edge: AlongColumns for op(A),
                 *         AlongRows for op(B).
                 * @param edge_runs What the strides say, read only where they decide.
                 */
                template<typename Access, OperandRuns Edge, typename Visit>
                [[nodiscard]] decltype(auto) visit_edge_runs([[maybe_unused]] bool edge_runs,
                                                             Visit&& visit)
                {
                    constexpr OperandRuns K_RUNS = GemmOperandTraits<Access>::K_RUNS;
                    if constexpr (K_RUNS == OperandRuns::EitherAxis)
                    {
                        if (edge_runs)
                            return visit(std::true_type{});
                        return visit(std::false_type{});
                    }
                    else
                    {
                        return visit(std::bool_constant<K_RUNS == Edge>{});
                    }
                }

                /**
                 * @brief Calls @p visit with the compile-time layouts of A and B the fast kernel
                 *        takes: whether A is column-major and whether B is row-major.
                 */
                template<typename AccessA, typename AccessB, typename Visit>
                [[nodiscard]] decltype(auto) visit_fast_float_layouts(bool a_col, bool b_row,
                                                                      Visit&& visit)
                {
                    return visit_edge_runs<AccessA, OperandRuns::AlongColumns>(
                        a_col, [&](auto a_edge)
                        {
                            return visit_edge_runs<AccessB, OperandRuns::AlongRows>(
                                b_row, [&](auto b_edge) { return visit(a_edge, b_edge); });
                        });
                }

                /**
                 * @brief Submits the fast kernel for compile-time layouts and load width; the
                 *        matrix units sum the tiles of a TensorFloatTile.
                 * @tparam Lanes As submit_tiled takes it.
                 */
                template<int Lanes, typename Shape, bool AColMajor, bool BRowMajor, bool FullWidth,
                         typename AccessA, typename AccessB, typename Out, typename Store>
                [[nodiscard]] sycl::event launch_fast_float(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k, const float* a,
                    const AccessA& a_access, int64_t str_a, const float* b,
                    const AccessB& b_access, int64_t str_b, Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, const Store& store,
                    const DepthSlices& slices, const FastFloatStaging& staging)
                {
                    using Kernel = FastFloatKernelOf<typename Shape::Exact, AColMajor, BRowMajor,
                                                     FullWidth, AccessA, AccessB, Out, Store>;
                    using Tile = sycl::local_accessor<typename Kernel::Vec4, 1>;
                    return submit_tiled<typename Kernel::Vec4, Lanes>(
                        queue, tiled_launch_range<Shape>(m, n, batch_size, slices), deps,
                        2 * Kernel::K_SA_FRAGS, 2 * Kernel::K_SB_FRAGS,
                        [&](const Tile& tile_a, const Tile& tile_b)
                        {
                            const Kernel kernel{
                                m, n, k, {a, a_access, str_a, staging.a_width},
                                {b, b_access.transposed(), str_b, staging.b_width}, c, str_c,
                                store, slices, tile_a, tile_b};
                            if constexpr (Shape::K_TENSOR_FLOAT)
                                return TensorFloatKernel<Kernel>{kernel};
                            else
                                return kernel;
                        });
                }

                /**
                 * @brief Computes a FLOAT32 product through the fast kernel of Shape.
                 * @tparam Lanes As submit_tiled takes it.
                 * @pre runs_fast_float holds, hosts_double_tile holds and a cut of @p slices is a
                 *      multiple of 4 K-steps.
                 * A TensorFloatTile whose operands miss the 4-float grid runs as its Exact tile.
                 */
                template<int Lanes, typename Shape, typename AccessA, typename AccessB,
                         typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_fast_float_stored(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k, const float* a,
                    const AccessA& a_access, int64_t str_a, const float* b,
                    const AccessB& b_access, int64_t str_b, Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, const Store& store,
                    const DepthSlices& slices)
                {
                    const FastFloatStaging staging = fast_float_staging<Shape>(
                        a, a_access, str_a, b, b_access, str_b, m, n, k);
                    return visit_fast_float_layouts<AccessA, AccessB>(
                        staging.a_col, staging.b_row, [&](auto a_col, auto b_row)
                        {
                            constexpr bool K_A_COL = decltype(a_col)::value;
                            constexpr bool K_B_ROW = decltype(b_row)::value;
                            if (stages_full_width<AccessA, AccessB>(staging.a_width,
                                                                    staging.b_width))
                                return launch_fast_float<Lanes, Shape, K_A_COL, K_B_ROW, true>(
                                    queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c,
                                    str_c, batch_size, deps, store, slices, staging);
                            using Exact = typename Shape::Exact;
                            return launch_fast_float<Lanes, Exact, K_A_COL, K_B_ROW, false>(
                                queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                                batch_size, deps, store, slices, staging);
                        });
                }
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
