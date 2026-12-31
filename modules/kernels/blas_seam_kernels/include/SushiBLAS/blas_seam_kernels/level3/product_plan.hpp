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
 * @brief Declares ProductPlan, the kernel one product runs on and what that kernel needs.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <cstdint>

#include <SushiBLAS/core/product_precision.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_split_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_choice.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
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
                StreamK,     /**< Resident workers that share the K tiles of the tiles. */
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
            StreamKPlan stream_k;        /**< The workers and scratch of a StreamK launch. */
            std::size_t scratch_bytes = 0; /**< Bytes the kind takes; 0 without scratch. */
            Core::ProductPrecision precision =
                Core::ProductPrecision::Float32; /**< How a Tiled launch rounds its factors. */
        };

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
    } // namespace Kernels
} // namespace SushiBLAS
