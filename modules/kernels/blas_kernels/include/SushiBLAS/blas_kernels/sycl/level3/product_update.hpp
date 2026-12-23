/**************************************************************************/
/* product_update.hpp                                                     */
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
 * @file product_update.hpp
 * @brief Defines ProductUpdate, the trailing update of a blocked substitution run as one product.
 * @author Mustafa Garip
 */

#pragma once

#include <cstdint>
#include <string_view>
#include <type_traits>
#include <vector>

#include <sycl/sycl.hpp>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/force_inline.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/substitution/running_solution.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_kernels.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/describe_operand.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/run_unscratched_product.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/triangular_solve_index.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/product_update_threshold.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        namespace SYCL
        {
            namespace Detail
            {
                /** @brief Is true when Brick reads every element off the diagonal through one OperandAccess. */
                template<typename Brick>
                struct DenseCoefficient : std::false_type
                {

                };

                /** @brief Reads the addressing of a dense brick. */
                template<>
                struct DenseCoefficient<DenseBrick> : std::true_type
                {
                    /** @brief Returns the addressing that reads element (s, t) of the triangle. */
                    [[nodiscard]] static constexpr OperandAccess access(const DenseBrick& brick) noexcept
                    {
                        return brick.access;
                    }
                };

                /** @brief Reads the addressing of the brick a unit diagonal wraps, which reads every element off the diagonal. */
                template<typename Inner>
                struct DenseCoefficient<UnitDiagonal<Inner>> : DenseCoefficient<Inner>
                {
                    /** @brief Returns the addressing of the wrapped brick. */
                    [[nodiscard]] static constexpr OperandAccess access(
                        const UnitDiagonal<Inner>& brick) noexcept
                    {
                        return DenseCoefficient<Inner>::access(brick.inner);
                    }
                };

                /** @brief Is true when an update policy's terms equal one subtracted sum, up to the order of the sum. */
                template<typename Update>
                struct SubtractsOneSum : std::false_type
                {

                };

                /** @brief Is true: RunningSubtraction subtracts each term from the running value. */
                template<>
                struct SubtractsOneSum<RunningSubtraction> : std::true_type
                {

                };

                /** @brief Is true when a block's trailing update can run as a product; false for any other type. */
                template<typename Block>
                struct TakesProductUpdate : std::false_type
                {

                };

                /** @brief Is true for T carried in T, a dense triangle and a plain subtraction. */
                template<typename T, typename Brick, typename Opening, typename Update>
                struct TakesProductUpdate<SubstitutionBlock<T, Brick, Opening, Update>>
                    : std::bool_constant<!RunningSolution<T>::K_NEEDS_WORKSPACE &&
                                         DenseCoefficient<Brick>::value &&
                                         SubtractsOneSum<Update>::value>
                {

                };

                /**
                 * @brief Stores `running - sum` into unknown (row, col) of the trailing steps,
                 *        running being what the opening gives that unknown.
                 * @tparam Opening An opening whose running value reads only b and the solution.
                 * @see kernels/README.md
                 */
                template<typename T, typename Opening>
                class OpenedSubtractStore final
                {
                    public:
                        /** @brief Binds the addressing of the unknowns, the opening and its pass. */
                        OpenedSubtractStore(OperandAccess unknown, Opening opening,
                                            bool opens) noexcept
                            : unknown_(unknown), opening_(opening), opens_(opens)
                        {

                        }

                        /** @brief Returns true: the update writes every unknown it reaches. */
                        [[nodiscard]] SUSHIBLAS_ALWAYS_INLINE constexpr bool
                        wants([[maybe_unused]] int64_t row0, [[maybe_unused]] int64_t rows,
                              [[maybe_unused]] int64_t col0,
                              [[maybe_unused]] int64_t cols) const noexcept
                        {
                            return true;
                        }

                        /**
                         * @brief Writes unknown (row, col) as its running value less sum.
                         * @param c The first trailing unknown of one batch entry.
                         */
                        SUSHIBLAS_ALWAYS_INLINE void operator()(T* c, int64_t row, int64_t col,
                                                               Accumulator<T> sum) const
                        {
                            const RunningSolution<T> x(c, nullptr, 0);
                            const int64_t at = unknown_.index(row, col);
                            x.set(at, opening_.running(c, x, at, opens_) - sum);
                        }

                    private:
                        /// @brief How unknown (step, vector) is addressed from the first one.
                        OperandAccess unknown_;

                        /// @brief How an unknown no pass touched is read.
                        Opening opening_;

                        /// @brief Whether no earlier pass touched b.
                        bool opens_;
                };
            } // namespace Detail

            /**
             * @brief Launches a block's trailing update as one product without scratch:
             *        B(trailing, :) = running - A(trailing, block) * X(block, :).
             * @see kernels/README.md
             */
            struct ProductUpdate
            {
                /**
                 * @brief Submits the update of the steps trailing names, ordered behind deps.
                 * @pre Detail::TakesProductUpdate<Block> holds; the trailing steps and the block's
                 *      steps are disjoint, so the product reads no unknown it writes.
                 */
                template<typename Block>
                [[nodiscard]] static Device::SubmittedEvents submit(
                    sycl::queue& queue, const std::vector<sycl::event>& deps, const Block& block,
                    const Indexing::TrailingRange& trailing)
                {
                    static_assert(Detail::TakesProductUpdate<Block>::value,
                                  "ProductUpdate needs a dense triangle and T carried in T");
                    using T = typename Block::Element;
                    using Opening = std::decay_t<decltype(block.opening)>;
                    using Brick = std::decay_t<decltype(block.triangle.brick)>;
                    using Store = Detail::OpenedSubtractStore<T, Opening>;

                    const RightHandSide<T>& rhs = block.rhs;
                    const OperandAccess coefficient =
                        Detail::DenseCoefficient<Brick>::access(block.triangle.brick);
                    const OperandAccess unknown{rhs.step_stride, rhs.vector_stride, false};
                    const int64_t m = trailing.count;
                    const int64_t n = rhs.vectors;
                    const int64_t k = block.last - block.first;
                    const int64_t str_a = block.triangle.batch_stride;
                    const T* a = block.triangle.a + coefficient.index(trailing.first, block.first);
                    const T* solved = rhs.data + rhs.index(block.first, 0);
                    T* c = rhs.data + rhs.index(trailing.first, 0);
                    const Store store(unknown, block.opening, block.opens);

                    const Device::Profile& profile = Device::profile_for(queue);
                    const ProductProblem problem{m, n, k, rhs.batches, PackedOverride{}};
                    const OperandTraits a_traits = describe_operand(a, coefficient, str_a);
                    const OperandTraits b_traits = describe_operand(solved, unknown, rhs.batch_stride);
                    const StoreTraits store_traits =
                        ProductKernels<T, OperandAccess, OperandAccess, Store>::store_traits();
                    std::string_view pin = Device::gemm_tile_pin();
                    if (pin.empty() && std::is_same<T, float>::value && k <= 256)
                    {
                        const int64_t large_tiles =
                            ((m + 127) / 128) * ((n + 127) / 128) * rhs.batches;
                        if (large_tiles < static_cast<int64_t>(profile.compute_units))
                            pin = "Dense";
                    }

                    // Without scratch the plan is the tiled or the no-local kernel.
                    const ProductPlan plan = plan_product<T>(profile, problem, a_traits, b_traits,
                                                             store_traits, false, pin,
                                                             GemmStrategy::automatic());
                    return run_unscratched_product<T>(queue, plan, m, n, k, a, coefficient, str_a,
                                                      solved, unknown, rhs.batch_stride, c,
                                                      rhs.batch_stride, rhs.batches, deps, store);
                }
            };

            /**
             * @brief Launches a block's trailing update by ProductUpdate where the block takes it
             *        and updates_by_product holds, and by IndexedUpdate otherwise.
             * @see kernels/README.md
             */
            struct PlannedUpdate
            {
                /** @brief Submits the update of the steps trailing names, ordered behind deps. */
                template<typename Block>
                [[nodiscard]] static Device::SubmittedEvents submit(
                    sycl::queue& queue, const std::vector<sycl::event>& deps, const Block& block,
                    const Indexing::TrailingRange& trailing)
                {
                    if constexpr (Detail::TakesProductUpdate<Block>::value)
                    {
                        if (updates_by_product(block.rhs.vectors, trailing.count,
                                               block.last - block.first))
                            return ProductUpdate::submit(queue, deps, block, trailing);
                    }
                    return IndexedUpdate::submit(queue, deps, block, trailing);
                }
            };
        } // namespace SYCL
    } // namespace Kernels
} // namespace SushiBLAS
