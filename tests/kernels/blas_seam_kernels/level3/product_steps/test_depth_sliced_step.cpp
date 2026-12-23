/**************************************************************************/
/* test_depth_sliced_step.cpp                                             */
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
 * @file test_depth_sliced_step.cpp
 * @brief Tests that a product drawn in two depth slices or more runs them.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/depth_sliced_step.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kind = Kernels::ProductPlan::Kind;
        } // namespace

        TEST(Small_DepthSlicedStep, TwoSlicesSettleOnTheirScratch)
        {
            ProductStepSubject product;
            product.plan.slices.slices = 2;
            product.plan.slices.scratch_bytes = 64;

            EXPECT_TRUE(product.settles<Kernels::ProductSteps::DepthSliced>());
            EXPECT_EQ(product.plan.kind, Kind::DepthSliced);
            EXPECT_EQ(product.plan.scratch_bytes, std::size_t{64});
        }

        TEST(Small_DepthSlicedStep, OneSliceSettlesNothing)
        {
            ProductStepSubject product;
            product.plan.slices.slices = 1;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::DepthSliced>());
        }
    } // namespace Test
} // namespace SushiBLAS
