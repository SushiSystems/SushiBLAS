/**************************************************************************/
/* matrix_gemm_driver.hpp                                                 */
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
 * @file matrix_gemm_driver.hpp
 * @brief Declares the kernel that runs a HALF product on any matrix-unit policy.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstdint>

#include <sycl/sycl.hpp>
#include <sycl/ext/oneapi/group_local_memory.hpp>

#include <SushiBLAS/launch/force_inline.hpp>

#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tile_order.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_emitter.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_block_task.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Holds one HALF product whose work-groups each sum a block of C on the
                 *        MatrixPolicy of PolicyT; a pass it does not serve gets an empty body.
                 * @tparam PolicyT A policy of MatrixPolicyCatalog; @tparam Block a GemmMatrixBlock.
                 * @tparam OrderA The order of a_access; @tparam OrderB of b_access.
                 * @tparam AccessA How op(A) is read; @tparam AccessB how op(B) is.
                 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
                 */
                template<typename PolicyT, typename Block, TileOrder OrderA, TileOrder OrderB,
                         typename Out, typename Store, typename AccessA = OperandAccess,
                         typename AccessB = OperandAccess>
                struct MatrixGemmDriver
                {
                    /** @brief Names the body the policy has for the block and the orders. */
                    using Policy = MatrixPolicy<PolicyT, Block, OrderA, OrderB>;

                    int64_t m;              /**< Rows of C. */
                    int64_t n;              /**< Columns of C. */
                    int64_t k;              /**< The depth of the product. */
                    const sycl::half* a;    /**< The first element of A. */
                    AccessA a_access;       /**< How op(A) is read as (row, k). */
                    int64_t str_a;          /**< The batch stride of A. */
                    const sycl::half* b;    /**< The first element of B. */
                    AccessB b_access;       /**< How op(B) is read as (column, k). */
                    int64_t str_b;          /**< The batch stride of B. */
                    Out* c;                 /**< The first element of C. */
                    int64_t str_c;          /**< The batch stride of C. */
                    Store store;            /**< Takes each finished sum of C. */
                    DepthSlices slices;     /**< The K-slices summed into separate partials. */
                    int64_t strip_width;    /**< Block rows of one strip of the group order. */

                    /** @brief Returns the launch properties of the policy. */
                    [[nodiscard]] constexpr auto get(
                        sycl::ext::oneapi::experimental::properties_tag) const noexcept
                    {
                        return Policy::kernel_properties();
                    }

                    /**
                     * @brief Computes the block of C this work-group owns.
                     * @see modules/kernels/blas_seam_kernels/README.md
                     */
                    SUSHIBLAS_ALWAYS_INLINE void operator()(sycl::nd_item<3> item) const
                    {
                        if constexpr (Policy::K_COMPILED)
                        {
                            using Task = MatrixBlockTaskOf<AccessA, AccessB>;
                            using Group = typename MatrixPolicyGroup<Policy, Task>::Type;
                            using Local = typename Group::Local;
                            static_assert(sizeof(Local) <= planned_local_bytes<PolicyT, Block>(),
                                          "the host plans by the bytes the policy states");

                            const Indexing::SliceGroup owner = Indexing::slice_group(
                                static_cast<int64_t>(item.get_group(0)), slices.count);
                            const int64_t n_blocks = static_cast<int64_t>(item.get_group_range(2));
                            const Indexing::BlockCoord block = Indexing::swizzled_block(
                                static_cast<int64_t>(item.get_group(1)) * n_blocks +
                                    static_cast<int64_t>(item.get_group(2)),
                                static_cast<int64_t>(item.get_group_range(1)), n_blocks,
                                strip_width);
                            const int64_t row0 = block.row * Block::K_BLOCK_M;
                            const int64_t col0 = block.col * Block::K_BLOCK_N;
                            if (!store.wants(row0, Block::K_BLOCK_M, col0, Block::K_BLOCK_N))
                                return;

                            const Task task{
                                {a + owner.batch * str_a, a_access, row0, m},
                                {b + owner.batch * str_b, b_access, col0, n},
                                Indexing::slice_depth_range(owner.slice, slices.depth, k)};
                            const auto local =
                                sycl::ext::oneapi::group_local_memory_for_overwrite<Local>(
                                    item.get_group());

                            typename Group::Registers held;
                            Group group(item, *local.get_raw(), task);
                            group.open(held);
                            for (int64_t k0 = task.depth.begin; k0 < task.depth.end;
                                 k0 += Block::K_TILE_K)
                            {
                                group.fetch_ahead(k0, held);
                                group.multiply(k0, held);
                                group.advance(k0, held);
                            }
                            group.finish(held, MatrixBlockEmitter<Out, Store>{
                                                   store,
                                                   c + owner.batch * str_c +
                                                       owner.slice * slices.c_stride,
                                                   row0, col0, m, n});
                        }
                        else
                        {
                            static_cast<void>(item);
                        }
                    }
                };
            } // namespace Detail
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
