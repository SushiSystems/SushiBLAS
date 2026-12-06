/**************************************************************************/
/* product_plan.hpp                                                       */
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
 * @file product_plan.hpp
 * @brief Declares plan_product, the one host rule that chooses the kernel of a level 3 product.
 * @author Mustafa Garip
 */

#pragma once

#include <complex>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>
#include <type_traits>

#include <sycl/sycl.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_split_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_operand_traits.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Holds the extents of one product and the blocking a caller packs it under.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct ProductProblem
        {
            int64_t m = 0;          /**< Rows of C. */
            int64_t n = 0;          /**< Columns of C. */
            int64_t k = 0;          /**< The summed extent. */
            int64_t batch_size = 1; /**< Products in the batch. */
            PackedOverride packing; /**< A blocking in place of the profile's; empty by default. */
        };

        /**
         * @brief Holds what the chooser reads of one operand.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct OperandTraits
        {
            bool rows_contiguous = false;  /**< Neighbouring columns of op(X) are adjacent. */
            bool matrix_fragments = false; /**< The matrix units can load the operand as it lies. */
        };

        /**
         * @brief Holds what the chooser reads of the store a product writes C through.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct StoreTraits
        {
            /** @brief Whether every block of C is written; a store that skips blocks runs on
             *         the packed, tiled or no-local kernel only. */
            bool writes_every_block = true;
        };

        /**
         * @brief Reads `Store::K_WRITES_EVERY_BLOCK`; a store that does not declare it is taken
         *        to skip blocks.
         */
        template<typename Store, typename = void>
        struct StoreWritesEveryBlock : std::false_type
        {

        };

        /** @brief Reads the constant a store declares. */
        template<typename Store>
        struct StoreWritesEveryBlock<Store, std::void_t<decltype(Store::K_WRITES_EVERY_BLOCK)>>
            : std::bool_constant<Store::K_WRITES_EVERY_BLOCK>
        {

        };

        /**
         * @brief Names, at compile time, the kernels a product of T over these access and store
         *        types can take; run_product instantiates only these, and plan_product agrees.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T, typename AccessA, typename AccessB, typename Store>
        struct ProductKernels
        {
            /** @brief Whether the store writes every block of C. */
            static constexpr bool K_FULL_STORE = StoreWritesEveryBlock<Store>::value;

            /** @brief Whether the depth slices and their fold can run. */
            static constexpr bool K_DEPTH_SLICED = K_FULL_STORE;

            /** @brief Whether the depth split can run. */
            static constexpr bool K_DEPTH_SPLIT = K_FULL_STORE;

            /** @brief Whether the HALF matrix-unit kernel can run. */
            static constexpr bool K_JOINT_MATRIX =
                K_FULL_STORE && std::is_same<T, sycl::half>::value &&
                GemmOperandTraits<AccessA>::K_MATRIX_FRAGMENTS &&
                GemmOperandTraits<AccessB>::K_MATRIX_FRAGMENTS;

            /** @brief Returns the store traits plan_product reads for this store. */
            [[nodiscard]] static constexpr StoreTraits store_traits() noexcept
            {
                return StoreTraits{K_FULL_STORE};
            }
        };

        /**
         * @brief Holds the kernel one product runs on and what that kernel needs.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        struct ProductPlan
        {
            /**
             * @brief Names the kernel a product runs on.
             * @see modules/kernels/blas_seam_kernels/README.md
             */
            enum class Kind : std::uint8_t
            {
                Packed,      /**< The packed product, on scratch panels. */
                DepthSliced, /**< Slices of K summed into scratch, then folded. */
                JointMatrix, /**< The HALF matrix units. */
                DepthSplit,  /**< Work-items that share the K extent of one block. */
                Tiled,       /**< The tiled kernel in the shape of role. */
                NoLocal      /**< The kernel without local memory. */
            };

            Kind kind = Kind::NoLocal;                  /**< The kernel to run. */
            GemmTileRole role = GemmTileRole::Balanced; /**< The shape of a Tiled launch. */
            GemmTileChoice tile;                        /**< The tile chooser's answer, pin included. */
            bool falls_back = false;     /**< Local memory is dedicated but hosts no catalog shape. */
            PackedProductPlan packed;    /**< The blocks of a Packed launch. */
            GemmDepthSlicePlan slices;   /**< The slices of a DepthSliced launch, or the ones a
                                              Packed plan falls back to. */
            DepthSplitPlan split;        /**< The geometry of a DepthSplit launch. */
            std::size_t scratch_bytes = 0; /**< Bytes the kind takes; 0 without scratch. */
        };

        /**
         * @brief Returns the DataType of an element type the GEMM kernels are compiled for.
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

        namespace Detail
        {
            /** @brief Returns plan with its kind and scratch set to the depth slices it holds. */
            [[nodiscard]] inline ProductPlan as_depth_sliced(ProductPlan plan) noexcept
            {
                plan.kind = ProductPlan::Kind::DepthSliced;
                plan.scratch_bytes = plan.slices.scratch_bytes;
                return plan;
            }
        } // namespace Detail

        /**
         * @brief Chooses the kernel of one product of T: the strategy when it names one; with
         *        scratch the packed product, else depth slices; then the matrix units, the depth
         *        split decided on the chosen tile, the tiled kernel and the no-local kernel.
         * @param scratch_available Whether the caller can hand the kernel scratch.
         * @param pin A role name, as `SB_GEMM_TILE` holds it; empty pins none.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] ProductPlan plan_product(const Device::Profile& profile,
                                               const ProductProblem& problem,
                                               [[maybe_unused]] OperandTraits a,
                                               OperandTraits b, StoreTraits store,
                                               bool scratch_available, std::string_view pin,
                                               GemmStrategy strategy) noexcept
        {
            using Kind = ProductPlan::Kind;
            const int64_t m = problem.m;
            const int64_t n = problem.n;
            const int64_t k = problem.k;
            const int64_t batch = problem.batch_size;

            ProductPlan plan;
            if (strategy.kind == GemmStrategyKind::LocalTiled)
            {
                plan.kind = Kind::Tiled;
                plan.role = strategy.role;
                return plan;
            }
            if (strategy.kind == GemmStrategyKind::NoLocal)
                return plan;

            if (scratch_available)
            {
                plan.packed = plan_packed_product<T>(profile, m, n, k, batch, problem.packing);
                if (store.writes_every_block)
                    plan.slices = plan_gemm_depth_slices<T>(profile, m, n, k, batch, pin);

                if (plan.packed.selected)
                {
                    plan.kind = Kind::Packed;
                    plan.scratch_bytes = plan.packed.scratch_bytes;
                    return plan;
                }
                if (plan.slices.slices >= 2)
                    return Detail::as_depth_sliced(plan);
            }

            if constexpr (std::is_same<T, sycl::half>::value)
            {
                if (store.writes_every_block && a.matrix_fragments && b.matrix_fragments &&
                    joint_matrix_extents_fit(profile, m, n, k))
                {
                    plan.kind = Kind::JointMatrix;
                    return plan;
                }
            }

            const auto shapes = gemm_tile_traits<T>();
            if (profile.has_dedicated_local_memory)
                plan.tile = choose_gemm_tile(profile, shapes,
                                             GemmTileProduct{m, n, k, batch, gemm_tile_dtype<T>()},
                                             pin);

            if (store.writes_every_block)
            {
                // The split is weighed against the tile the product would otherwise launch.
                const GemmTileTraits& tiled =
                    shapes[static_cast<std::size_t>(plan.tile.role.value_or(GemmTileRole::Balanced))];
                plan.split = plan_depth_split<T>(profile, m, n, k, batch, b.rows_contiguous, tiled);
                if (plan.split.width != 0)
                {
                    plan.kind = Kind::DepthSplit;
                    return plan;
                }
            }

            if (plan.tile.role)
            {
                plan.kind = Kind::Tiled;
                plan.role = *plan.tile.role;
                return plan;
            }

            plan.falls_back = profile.has_dedicated_local_memory;
            return plan;
        }

        /**
         * @brief Returns the plan scratch of scratch_bytes can run: the packed product or the
         *        depth slices of a plan drawn with scratch, when the scratch holds them.
         * @return Nothing when the plan needs no scratch or the scratch holds neither; the
         *         caller then runs plan_product drawn without scratch.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] std::optional<ProductPlan> ready_scratch_plan(
            const ProductPlan& plan, const void* scratch, std::size_t scratch_bytes) noexcept
        {
            if (plan.kind == ProductPlan::Kind::Packed &&
                packed_product_is_ready(plan.packed, scratch, scratch_bytes))
                return plan;
            if ((plan.kind == ProductPlan::Kind::Packed ||
                 plan.kind == ProductPlan::Kind::DepthSliced) &&
                plan.slices.slices >= 2 &&
                depth_slices_are_ready<T>(plan.slices, scratch, scratch_bytes))
                return Detail::as_depth_sliced(plan);
            return std::nullopt;
        }

        /**
         * @brief Returns the plan a launch runs: ready_scratch_plan of planned when the scratch
         *        holds it, else plan_product drawn without scratch.
         * @param planned plan_product drawn with scratch for the same product and store.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] ProductPlan settle_product_plan(const ProductPlan& planned,
                                                      const void* scratch,
                                                      std::size_t scratch_bytes,
                                                      const Device::Profile& profile,
                                                      const ProductProblem& problem,
                                                      OperandTraits a, OperandTraits b,
                                                      StoreTraits store,
                                                      std::string_view pin) noexcept
        {
            if (const std::optional<ProductPlan> ready =
                    ready_scratch_plan<T>(planned, scratch, scratch_bytes))
                return *ready;
            return plan_product<T>(profile, problem, a, b, store, false, pin,
                                   GemmStrategy::automatic());
        }
    } // namespace Kernels
} // namespace SushiBLAS
