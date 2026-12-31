/**************************************************************************/
/* plan_product.hpp                                                       */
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
 * @file plan_product.hpp
 * @brief Declares plan_product, the one host rule that chooses the kernel of a level 3 product.
 * @author Mustafa Garip
 */

#pragma once

#include <string_view>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_step_list.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/depth_sliced_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/depth_split_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/draw_depth_slices_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/draw_precision_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/draw_tile_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/joint_matrix_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/named_strategy_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/no_local_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/packed_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/stream_k_step.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/tiled_step.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /** @brief Holds the order in which the kernels of a product are tried. */
        using ProductStepOrder =
            ProductStepList<ProductSteps::DrawPrecision, ProductSteps::NamedStrategy,
                            ProductSteps::DrawDepthSlices, ProductSteps::Packed,
                            ProductSteps::StreamK,
                            ProductSteps::DepthSliced, ProductSteps::JointMatrix,
                            ProductSteps::DrawTile, ProductSteps::DepthSplit,
                            ProductSteps::Tiled, ProductSteps::NoLocal>;

        /**
         * @brief Chooses the kernel of one product of T by the steps of ProductStepOrder.
         * @param scratch_available Whether the caller can hand the kernel scratch.
         * @param pin A role name, as `SB_GEMM_TILE` holds it; empty pins none.
         * @see modules/kernels/blas_seam_kernels/README.md
         */
        template<typename T>
        [[nodiscard]] ProductPlan plan_product(const Device::Profile& profile,
                                               const ProductProblem& problem,
                                               OperandTraits a, OperandTraits b,
                                               StoreTraits store,
                                               bool scratch_available, std::string_view pin,
                                               GemmStrategy strategy) noexcept
        {
            return ProductStepOrder::plan<T>(ProductRequest{
                profile, problem, a, b, store, scratch_available, pin, strategy});
        }
    } // namespace Kernels
} // namespace SushiBLAS
