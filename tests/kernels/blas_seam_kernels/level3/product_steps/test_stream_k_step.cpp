/**************************************************************************/
/* test_stream_k_step.cpp                                                 */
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
 * @file test_stream_k_step.cpp
 * @brief Tests which products resident workers share, and the scratch their plan leases.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/core/product_precision.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/stream_k_step.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kind = Kernels::ProductPlan::Kind;

            /** @brief Returns the product of order 1024 that one worker a unit shares. */
            [[nodiscard]] ProductStepSubject shared_product()
            {
                ProductStepSubject product;
                product.profile = folding_sm_86();
                product.problem = Kernels::ProductProblem{1024, 1024, 1024, 1, {}};
                product.a.vector_fetch = product.b.vector_fetch = true;
                return product;
            }
        } // namespace

        TEST(Small_StreamKStep, OperandsLoadedByVectorAreSharedByOneWorkerAUnit)
        {
            ProductStepSubject product = shared_product();

            EXPECT_TRUE(product.settles<Kernels::ProductSteps::StreamK>());
            EXPECT_EQ(product.plan.kind, Kind::StreamK);
            EXPECT_EQ(product.plan.stream_k.workers, 80);
        }

        TEST(Small_StreamKStep, TheScratchHoldsTheLargerOfTheWorkersAndTheSlices)
        {
            ProductStepSubject product = shared_product();
            product.plan.slices.slices = 2;
            product.plan.slices.scratch_bytes = std::size_t{1} << 40;

            EXPECT_TRUE(product.settles<Kernels::ProductSteps::StreamK>());
            EXPECT_EQ(product.plan.scratch_bytes, std::size_t{1} << 40);
        }

        TEST(Small_StreamKStep, AProductThatAdmitsNoWaitingGroupsIsNotShared)
        {
            ProductStepSubject product = shared_product();
            product.problem.admits_waiting_groups = false;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::StreamK>());
        }

        TEST(Small_StreamKStep, AProductThatRoundsItsFactorsIsNotShared)
        {
            ProductStepSubject product = shared_product();
            product.plan.precision = Core::ProductPrecision::TensorFloat32;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::StreamK>());
        }

        TEST(Small_StreamKStep, APinnedTileIsNotShared)
        {
            ProductStepSubject product = shared_product();
            product.pin = "Large";

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::StreamK>());
        }

        TEST(Small_StreamKStep, OperandsLoadedByElementAreNotShared)
        {
            ProductStepSubject product = shared_product();
            product.a.vector_fetch = product.b.vector_fetch = false;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::StreamK>());
        }
    } // namespace Test
} // namespace SushiBLAS
