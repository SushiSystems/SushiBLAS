/**************************************************************************/
/* test_depth_split_step.cpp                                              */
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
 * @file test_depth_split_step.cpp
 * @brief Tests which products split their depth among the items of a group.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/depth_split_step.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kind = Kernels::ProductPlan::Kind;
        } // namespace

        TEST(Small_DepthSplitStep, ASmallCWithADeepSumSettles)
        {
            ProductStepSubject product;
            product.problem = Kernels::ProductProblem{64, 64, 100000, 1, {}};

            EXPECT_TRUE(product.settles<Kernels::ProductSteps::DepthSplit>());
            EXPECT_EQ(product.plan.kind, Kind::DepthSplit);
        }

        TEST(Small_DepthSplitStep, AStoreThatSkipsBlocksSettlesNothing)
        {
            ProductStepSubject product;
            product.problem = Kernels::ProductProblem{64, 64, 100000, 1, {}};
            product.store.writes_every_block = false;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::DepthSplit>());
        }
    } // namespace Test
} // namespace SushiBLAS
