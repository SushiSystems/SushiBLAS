/**************************************************************************/
/* test_sum_depth_slices.cpp                                              */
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
 * @file test_sum_depth_slices.cpp
 * @brief Tests which tile shape the slices of a plan are summed with.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_depth_slice_plan.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/sum_depth_slices.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::GemmTileRole;

            /// @brief K-steps per slice, three whole K tiles.
            constexpr int64_t K_SLICE_DEPTH = 48;
        } // namespace

        TEST(Small_GemmDepthSlicedRole, TheVisitorSeesTheShapeOfTheRoleOfThePlan)
        {
            const Kernels::GemmDepthSlicePlan compact{3, K_SLICE_DEPTH, 0, GemmTileRole::Compact};
            const Kernels::GemmDepthSlicePlan large{3, K_SLICE_DEPTH, 0, GemmTileRole::Large};
            const auto role_of = [](auto tile) { return decltype(tile)::K_ROLE; };

            EXPECT_EQ(Kernels::SYCL::Detail::visit_slice_tile<double>(compact, role_of),
                      GemmTileRole::Compact);
            EXPECT_EQ(Kernels::SYCL::Detail::visit_slice_tile<double>(large, role_of),
                      GemmTileRole::Large);
        }
    } // namespace Test
} // namespace SushiBLAS
