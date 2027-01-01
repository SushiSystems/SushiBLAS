/**************************************************************************/
/* test_settle_product_plan.cpp                                           */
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
 * @file test_settle_product_plan.cpp
 * @brief Tests which plan a launch runs once the scratch it was given is known.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/tensor_float_support.hpp>
#include <SushiBLAS/core/product_precision.hpp>
#include <SushiBLAS/launch/device_architecture.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/settle_product_plan.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kind = Kernels::ProductPlan::Kind;

            /** @brief Returns the plan, with scratch, of a FLOAT32 subject. */
            [[nodiscard]] Kernels::ProductPlan planned(const ProductStepSubject& p)
            {
                return Kernels::plan_product<float>(p.profile, p.problem, p.a, p.b, p.store, true,
                                                    p.pin, p.strategy);
            }

            /** @brief Returns a product resident workers share, its slices leased too. */
            [[nodiscard]] ProductStepSubject shared_product()
            {
                ProductStepSubject product;
                product.profile = folding_sm_86();
                product.problem = Kernels::ProductProblem{256, 2304, 2888, 1, {}};
                product.a.vector_fetch = product.b.vector_fetch = true;
                return product;
            }

            /// @brief Stands for scratch: the checks read its address, never its bytes.
            alignas(64) unsigned char scratch_start = 0;

            /** @brief Returns the plan a subject runs when it is given @p bytes of scratch. */
            [[nodiscard]] Kernels::ProductPlan settled(const ProductStepSubject& p,
                                                       std::size_t bytes)
            {
                return Kernels::settle_product_plan<float>(planned(p), &scratch_start, bytes,
                                                           p.profile, p.problem, p.a, p.b, p.store,
                                                           p.pin);
            }
        } // namespace

        TEST(Small_SettleProductPlan, ScratchThatHoldsOnlyTheStreamKLaunchIsNotReady)
        {
            const Kernels::ProductPlan plan = planned(shared_product());
            const std::size_t bytes = plan.stream_k.scratch_bytes;

            EXPECT_FALSE(
                Kernels::ready_scratch_plan<float>(plan, &scratch_start, bytes).has_value());
        }

        TEST(Small_SettleProductPlan, ScratchTooSmallForThePackedPlanIsNotReady)
        {
            ProductStepSubject product;
            product.profile = packing_cpu();
            const Kernels::ProductPlan plan = planned(product);

            EXPECT_FALSE(
                Kernels::ready_scratch_plan<float>(plan, &scratch_start, 1).has_value());
        }

        TEST(Small_SettleProductPlan, ScratchThatHoldsTheDepthSlicesRunsThem)
        {
            const ProductStepSubject product;

            EXPECT_EQ(settled(product, planned(product).scratch_bytes).kind, Kind::DepthSliced);
        }

        TEST(Small_SettleProductPlan, ScratchTooSmallForAnySliceRunsAPlanWithoutScratch)
        {
            EXPECT_EQ(settled(ProductStepSubject{}, 1).scratch_bytes, std::size_t{0});
        }

        TEST(Small_SettleProductPlan, ALaunchThatStatesNoPrecisionRoundsAsItsPlanDoes)
        {
            if (!Kernels::K_COMPILES_TENSOR_FLOAT)
                GTEST_SKIP() << "the SYCL implementation has no element of 11 bits";

            ProductStepSubject product;
            product.profile = matrix_gpu(Device::MatrixUnit::NvidiaMmaSm80, 860);
            product.a.vector_fetch = product.b.vector_fetch = true;
            Kernels::ProductPlan rounding = planned(product);
            rounding.precision = Core::ProductPrecision::TensorFloat32;

            const Kernels::ProductPlan plan = Kernels::settle_product_plan<float>(
                rounding, nullptr, 0, product.profile, product.problem, product.a, product.b,
                product.store, product.pin);

            EXPECT_EQ(plan.precision, Core::ProductPrecision::TensorFloat32);
        }
    } // namespace Test
} // namespace SushiBLAS
