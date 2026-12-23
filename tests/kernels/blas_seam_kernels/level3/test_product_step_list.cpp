/**************************************************************************/
/* test_product_step_list.cpp                                             */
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
 * @file test_product_step_list.cpp
 * @brief Tests the order in which planning steps run and that the first one to settle ends the
 *        plan.
 * @author Mustafa Garip
 */

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_step_list.hpp>

#include "support/product_step_subject.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Names a step that writes one field and settles nothing. */
            struct DrawsTwoSlices
            {
                /** @brief Writes the slices; returns false. */
                template<typename T>
                [[nodiscard]] static bool settle(const Kernels::ProductRequest&,
                                                 Kernels::ProductPlan& plan) noexcept
                {
                    plan.slices.slices = 2;
                    return false;
                }
            };

            /** @brief Names a step that settles on one role. */
            template<Kernels::GemmTileRole Role>
            struct SettlesOn
            {
                /** @brief Writes the role; returns true. */
                template<typename T>
                [[nodiscard]] static bool settle(const Kernels::ProductRequest&,
                                                 Kernels::ProductPlan& plan) noexcept
                {
                    plan.role = Role;
                    return true;
                }
            };

            /** @brief Returns the plan a list gives the subject. */
            template<typename List>
            [[nodiscard]] Kernels::ProductPlan plan_by(const ProductStepSubject& p)
            {
                return List::template plan<float>(p.request());
            }
        } // namespace

        TEST(Small_ProductStepList, TheFirstStepToSettleEndsThePlan)
        {
            using List = Kernels::ProductStepList<SettlesOn<Kernels::GemmTileRole::Wide>,
                                                  SettlesOn<Kernels::GemmTileRole::Large>>;

            EXPECT_EQ(plan_by<List>(ProductStepSubject{}).role, Kernels::GemmTileRole::Wide);
        }

        TEST(Small_ProductStepList, AStepThatSettlesNothingLeavesItsFieldsInThePlan)
        {
            using List =
                Kernels::ProductStepList<DrawsTwoSlices, SettlesOn<Kernels::GemmTileRole::Large>>;

            const Kernels::ProductPlan plan = plan_by<List>(ProductStepSubject{});

            EXPECT_EQ(plan.slices.slices, 2);
            EXPECT_EQ(plan.role, Kernels::GemmTileRole::Large);
        }
    } // namespace Test
} // namespace SushiBLAS
