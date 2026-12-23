/**************************************************************************/
/* test_named_strategy_step.cpp                                           */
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
 * @file test_named_strategy_step.cpp
 * @brief Tests that a product runs the kernel its caller names and is left open when none is named.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_steps/named_strategy_step.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kind = Kernels::ProductPlan::Kind;
        } // namespace

        TEST(Small_NamedStrategy, ATiledStrategySettlesOnTheRoleItNames)
        {
            ProductStepSubject product;
            product.strategy = Kernels::GemmStrategy::local_tiled(Kernels::GemmTileRole::Wide);

            EXPECT_TRUE(product.settles<Kernels::ProductSteps::NamedStrategy>());
            EXPECT_EQ(product.plan.kind, Kind::Tiled);
            EXPECT_EQ(product.plan.role, Kernels::GemmTileRole::Wide);
        }

        TEST(Small_NamedStrategy, ANoLocalStrategySettlesOnTheKernelWithoutLocalMemory)
        {
            ProductStepSubject product;
            product.strategy = Kernels::GemmStrategy::no_local();

            EXPECT_TRUE(product.settles<Kernels::ProductSteps::NamedStrategy>());
            EXPECT_EQ(product.plan.kind, Kind::NoLocal);
        }

        TEST(Small_NamedStrategy, AnAutomaticStrategySettlesNothing)
        {
            ProductStepSubject product;

            EXPECT_FALSE(product.settles<Kernels::ProductSteps::NamedStrategy>());
        }
    } // namespace Test
} // namespace SushiBLAS
