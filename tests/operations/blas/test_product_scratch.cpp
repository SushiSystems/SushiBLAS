/**************************************************************************/
/* test_product_scratch.cpp                                               */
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
 * @file test_product_scratch.cpp
 * @brief Tests that a level 3 product plans by its dtype and leases the scratch its plan names.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/product_problem.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/gemm_tile_pin.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>

#include <SushiBLAS/blas/product_scratch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The extent of every axis of the product; large enough for a packed plan.
            constexpr int64_t K_PRODUCT_EXTENT = 512;

            /** @brief Returns a CPU profile whose blocking packs a product of K_PRODUCT_EXTENT. */
            Device::Profile packing_profile()
            {
                Device::Profile profile;
                profile.is_cpu = true;
                profile.compute_units = 4;
                profile.blocking.min_operand_bytes = 0;
                profile.blocking.min_register_blocks = 1;
                return profile;
            }

            /** @brief Returns the square product of K_PRODUCT_EXTENT. */
            Kernels::ProductProblem square_problem()
            {
                Kernels::ProductProblem problem;
                problem.m = K_PRODUCT_EXTENT;
                problem.n = K_PRODUCT_EXTENT;
                problem.k = K_PRODUCT_EXTENT;
                return problem;
            }
        } // namespace

        /// @brief Plans and leases product scratch on host tensors.
        class Small_ProductScratch : public HostEngineTest
        {

        };

        TEST_F(Small_ProductScratch, AnIntegerDtypeGetsAPlanWithoutScratch)
        {
            const Kernels::ProductPlan plan = Internal::plan_scratched_product(
                Core::DataType::Int32, packing_profile(), square_problem(), {}, {}, {});

            EXPECT_EQ(plan.scratch_bytes, std::size_t{0});
        }

        TEST_F(Small_ProductScratch, AFloat64ProductGetsThePlanOfDoubleWithScratchAvailable)
        {
            const Kernels::ProductPlan expected = Kernels::plan_product<double>(
                packing_profile(), square_problem(), {}, {}, {}, true, Device::gemm_tile_pin(),
                Kernels::GemmStrategy::automatic());

            const Kernels::ProductPlan plan = Internal::plan_scratched_product(
                Core::DataType::Float64, packing_profile(), square_problem(), {}, {}, {});

            EXPECT_EQ(plan.kind, expected.kind);
            EXPECT_EQ(plan.scratch_bytes, expected.scratch_bytes);
        }


    } // namespace Test
} // namespace SushiBLAS
