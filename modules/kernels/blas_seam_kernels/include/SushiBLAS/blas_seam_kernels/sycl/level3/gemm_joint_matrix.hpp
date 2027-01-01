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
 * @brief Declares the HALF GEMM on matrix units: which policy runs a product, and its launch.
 * @author Mustafa Garip
 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/logger.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/outer_groups.hpp>

#include <SushiBLAS/blas_seam_kernels/extent_index.hpp>
#include <SushiBLAS/blas_seam_kernels/gemm_index.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/operand_tile_orders.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/gemm_store.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_gemm_driver.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policies.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /**
                 * @brief Returns whether one HALF operand is read in 16-byte chunks: its strides
                 *        fit and it starts on 16 bytes.
                 */
                template<typename Access>
                [[nodiscard]] bool joint_matrix_operand(const sycl::half* p, const Access& s,
                                                        int64_t stride_batch) noexcept
                {
                    constexpr std::uintptr_t K_CHUNK_BYTES =
                        static_cast<std::uintptr_t>(GemmJointMatrixTile::K_LEAD_MULTIPLE) *
                        sizeof(sycl::half);
                    return GemmOperandTraits<Access>::matrix_fragments_fit(s, stride_batch) &&
                           reinterpret_cast<std::uintptr_t>(p) % K_CHUNK_BYTES == 0;
                }

                /** @brief Returns what choose_matrix_policy reads of a product. */
                template<typename AccessA, typename AccessB>
                [[nodiscard]] MatrixProduct matrix_product(
                    int64_t m, int64_t n, int64_t k, const AccessA& a_access,
                    const AccessB& b_access, int64_t batch_size,
                    const DepthSlices& slices) noexcept
                {
                    using TraitsA = GemmOperandTraits<AccessA>;
                    using TraitsB = GemmOperandTraits<AccessB>;
                    return MatrixProduct{m,
                                         n,
                                         k,
                                         batch_size,
                                         TraitsA::rows_contiguous(a_access),
                                         TraitsB::rows_contiguous(b_access),
                                         TraitsA::lead(a_access),
                                         TraitsB::lead(b_access),
                                         slices.depth > 0,
                                         TraitsA::K_GATHERED || TraitsB::K_GATHERED};
                }

                /**
                 * @brief Returns whether a HALF product can run on gemm_joint_matrix: both operands
                 *        are read in 16-byte chunks and choose_matrix_policy names a policy.
                 * @see modules/kernels/blas_seam_kernels/README.md
                 */
                template<typename AccessA, typename AccessB>
                [[nodiscard]] bool joint_matrix_fits(
                    const Device::Profile& profile, int64_t m, int64_t n, int64_t k,
                    const sycl::half* a, const AccessA& a_access, int64_t str_a,
                    const sycl::half* b, const AccessB& b_access, int64_t str_b,
                    int64_t batch_size, const DepthSlices& slices = DepthSlices{}) noexcept
                {
                    return joint_matrix_operand(a, a_access, str_a) &&
                           joint_matrix_operand(b, b_access, str_b) &&
                           choose_matrix_policy(profile, matrix_product(m, n, k, a_access, b_access,
                                                                        batch_size, slices))
                               .runs();
                }

                /** @brief Carries a policy and its block as a type. */
                template<typename PolicyT, typename BlockT>
                struct MatrixPolicyTag
                {
                    using Policy = PolicyT; /**< The policy. */
                    using Block = BlockT;   /**< The block of C. */

                    /** @brief Holds the number the host's table has for the policy. */
                    static constexpr MatrixPolicyId K_ID = K_MATRIX_POLICY_ID<PolicyT>;
                };

                /**
                 * @brief Launches a HALF product on one policy, whether or not the device serves it.
                 * @tparam PolicyT A policy of MatrixPolicyCatalog.
                 * @tparam Block GemmJointMatrixTile or GemmJointMatrixSmallTile.
                 * @pre joint_matrix_operand holds for both operands, and the image the device loads
                 *      compiles the policy's body.
                 * @see docs/design/PUBLIC_SEAM/KERNEL_POLICIES.md
                 */
                template<typename PolicyT, typename Block, typename AccessA, typename AccessB,
                         typename Out, typename Store>
                [[nodiscard]] sycl::event gemm_matrix_policy_stored(
                    sycl::queue& queue, int64_t m, int64_t n, int64_t k,
                    const sycl::half* a, AccessA a_access, int64_t str_a,
                    const sycl::half* b, AccessB b_access, int64_t str_b,
                    Out* c, int64_t str_c,
                    int64_t batch_size, const std::vector<sycl::event>& deps, Store store,
                    DepthSlices slices = DepthSlices{})
                {
                    // The kernel reads both operands as (edge, k), so op(B) enters transposed.
                    const auto b_edge = b_access.transposed();
                    using EdgeB = std::decay_t<decltype(b_edge)>;
                    const std::size_t rows =
                        static_cast<std::size_t>(Indexing::ceil_div(m, Block::K_BLOCK_M));
                    const std::size_t columns =
                        static_cast<std::size_t>(Indexing::ceil_div(n, Block::K_BLOCK_N)) *
                        Block::K_WG_ITEMS;
                    const sycl::range<3> local(1, 1, Block::K_WG_ITEMS);
                    const int64_t strip_width =
                        Device::cta_swizzle_width(Device::profile_for(queue).cache_bytes);

                    return visit_operand_orders(a_access, b_edge, [&](auto orders)
                    {
                        using Orders = decltype(orders);
                        using Kernel = MatrixGemmDriver<PolicyT, Block, Orders::K_A, Orders::K_B,
                                                        Out, Store, AccessA, EdgeB>;
                        return Launch::Detail::submit_in_batches(
                            batch_size, most_batch_entries(slices), deps,
                            [&](int64_t first, int64_t entries,
                                const std::vector<sycl::event>& after)
                        {
                            const Kernel kernel{m, n, k, a + first * str_a, a_access, str_a,
                                                b + first * str_b, b_edge, str_b,
                                                c + first * str_c, str_c, store, slices,
                                                strip_width};
                            const sycl::range<3> global(
                                static_cast<std::size_t>(entries * slices.count), rows, columns);
                            return queue.submit([&](sycl::handler& h)
                            {
                                h.depends_on(after);
                                h.parallel_for(sycl::nd_range<3>(global, local), kernel);
                            });
                        });
                    });
                }

                /**
                 * @brief Calls visitor with the MatrixPolicyTag of a choice when this build can
                 *        launch it.
                 * @tparam Gathered Whether the product needs a policy that gathers.
                 * @tparam Policies The policies of MatrixPolicyCatalog.
                 * @return Nothing when no compiled policy is the chosen one.
                 */
                template<bool Gathered, typename Visitor, typename... Policies>
                [[nodiscard]] std::optional<sycl::event> visit_matrix_policy(
                    const MatrixPolicyChoice& choice, Visitor&& visitor,
                    MatrixPolicyList<Policies...>)
                {
                    std::optional<sycl::event> launched;
                    const auto try_block = [&](auto tag)
                    {
                        using Tag = decltype(tag);
                        constexpr bool K_SMALL =
                            Tag::Block::K_BLOCK_M == GemmJointMatrixSmallTile::K_BLOCK_M;
                        constexpr bool K_READS = !Gathered || Tag::Policy::K_FACTS.gathers;
                        if constexpr (K_READS && matrix_policy_is_launched(Tag::K_ID, K_SMALL))
                        {
                            if (choice.policy == Tag::K_ID && choice.small_block == K_SMALL)
                                launched = visitor(tag);
                        }
                    };
                    (try_block(MatrixPolicyTag<Policies, GemmJointMatrixTile>{}), ...);
                    (try_block(MatrixPolicyTag<Policies, GemmJointMatrixSmallTile>{}), ...);
                    return launched;
                }
            } // namespace Detail

            /**
             * @brief Computes op(A) * op(B) in HALF on the matrix units, accumulating in FLOAT32,
             *        and hands each sum to a store.
             * @tparam Store Has `wants(row0, rows, col0, cols)` and `operator()(c, row, col, sum)`.
             * @pre Detail::joint_matrix_fits holds for the product; std::runtime_error otherwise.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            template<typename AccessA, typename AccessB, typename Out, typename Store>
            [[nodiscard]] sycl::event gemm_joint_matrix_stored(
                sycl::queue& queue, int64_t m, int64_t n, int64_t k,
                const sycl::half* a, AccessA a_access, int64_t str_a,
                const sycl::half* b, AccessB b_access, int64_t str_b,
                Out* c, int64_t str_c,
                int64_t batch_size, const std::vector<sycl::event>& deps, Store store,
                Detail::DepthSlices slices = Detail::DepthSlices{})
            {
                const MatrixPolicyChoice choice = choose_matrix_policy(
                    Device::profile_for(queue),
                    Detail::matrix_product(m, n, k, a_access, b_access, batch_size, slices));
                constexpr bool K_GATHERED = GemmOperandTraits<AccessA>::K_GATHERED ||
                                            GemmOperandTraits<AccessB>::K_GATHERED;
                const std::optional<sycl::event> launched = Detail::visit_matrix_policy<K_GATHERED>(
                    choice, [&](auto tag)
                    {
                        using Tag = decltype(tag);
                        return Detail::gemm_matrix_policy_stored<typename Tag::Policy,
                                                                 typename Tag::Block>(
                            queue, m, n, k, a, a_access, str_a, b, b_access, str_b, c, str_c,
                            batch_size, deps, store, slices);
                    },
                    MatrixPolicyCatalog{});
                SB_THROW_IF(!launched, "no compiled matrix-unit policy serves the HALF product");
                return *launched;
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
