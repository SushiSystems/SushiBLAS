/**************************************************************************/
/* settle_product_plan.hpp                                                */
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
 * @file settle_product_plan.hpp
 * @brief Declares which plan a launch runs once the scratch it was given is known.
 * @author Mustafa Garip
 */

#pragma once

#include <cstddef>
#include <optional>
#include <string_view>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/packed_product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/stream_k_plan.hpp>

namespace SushiBLAS
{
    namespace Kernels
    {
        /**
         * @brief Returns the plan scratch of scratch_bytes can run: the packed product, the
         *        stream-K launch or the depth slices of a plan drawn with scratch, when the scratch
         *        holds them.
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
            if (plan.kind == ProductPlan::Kind::StreamK &&
                stream_k_is_ready(plan.stream_k, scratch, scratch_bytes) &&
                (plan.slices.slices < 2 ||
                 depth_slices_are_ready<T>(plan.slices, scratch, scratch_bytes)))
                return plan;
            if ((plan.kind == ProductPlan::Kind::Packed ||
                 plan.kind == ProductPlan::Kind::StreamK ||
                 plan.kind == ProductPlan::Kind::DepthSliced) &&
                plan.slices.slices >= 2 &&
                depth_slices_are_ready<T>(plan.slices, scratch, scratch_bytes))
                return Detail::as_depth_sliced(plan);
            return std::nullopt;
        }

        /**
         * @brief Returns the plan a launch runs: ready_scratch_plan of planned when the scratch
         *        holds it, else plan_product drawn without scratch in the precision of planned.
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
            ProductProblem unscratched = problem;
            unscratched.precision = planned.precision;
            return plan_product<T>(profile, unscratched, a, b, store, false, pin,
                                   GemmStrategy::automatic());
        }
    } // namespace Kernels
} // namespace SushiBLAS
