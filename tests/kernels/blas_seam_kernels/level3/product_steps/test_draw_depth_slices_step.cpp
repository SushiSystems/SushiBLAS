/**************************************************************************/
/* test_draw_depth_slices_step.cpp                                        */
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
 * @file test_draw_depth_slices_step.cpp
 * @brief Tests when depth slices are drawn for a product and that drawing them settles nothing.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/draw_depth_slices_step.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kind = Kernels::ProductPlan::Kind;
        } // namespace

        TEST(Small_DrawDepthSlices, AnIdleCardDrawsSlicesAndSettlesNothing)
        {
            ProductStepSubject product;
            product.profile = sm_86();

            // Two by nine Large tiles; 18 slices bring them to 324 groups, four a unit.
            EXPECT_FALSE(product.settles<Kernels::ProductSteps::DrawDepthSlices>());
            EXPECT_EQ(product.plan.slices.slices, 18);
        }

        TEST(Small_DrawDepthSlices, AProductWithoutScratchDrawsNone)
        {
            ProductStepSubject product;
            product.scratch_available = false;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::DrawDepthSlices>());
            EXPECT_EQ(product.plan.slices.slices, 0);
        }

        TEST(Small_DrawDepthSlices, AStoreThatSkipsBlocksDrawsNone)
        {
            ProductStepSubject product;
            product.store.writes_every_block = false;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::DrawDepthSlices>());
            EXPECT_EQ(product.plan.slices.slices, 0);
        }
    } // namespace Test
} // namespace SushiBLAS
