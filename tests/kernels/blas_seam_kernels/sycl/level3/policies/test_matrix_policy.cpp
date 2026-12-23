/**************************************************************************/
/* test_matrix_policy.cpp                                                 */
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
 * @file test_matrix_policy.cpp
 * @brief Tests the local memory the host plans for the work-group of a matrix-unit policy.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_joint_matrix_tile.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/sycl/level3/policies/matrix_policy.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Policies = Kernels::MatrixPolicies;
            using Kernels::SYCL::Detail::planned_local_bytes;
            using Large = Kernels::GemmJointMatrixTile;
            using Small = Kernels::GemmJointMatrixSmallTile;
        } // namespace

        TEST(Small_MatrixPolicy, ThreeUnpaddedStagesArePlannedForTheAsynchronousPolicy)
        {
            // 3 stages of (M + N) lines of 32 halves.
            EXPECT_EQ((planned_local_bytes<Policies::NvptxMmaSm80, Large>()), std::size_t{36864});
            EXPECT_EQ((planned_local_bytes<Policies::NvptxMmaSm80, Small>()), std::size_t{24576});
        }

        TEST(Small_MatrixPolicy, TwoPaddedStagesArePlannedForAPrefetchedPolicy)
        {
            // 2 stages of (M + N) lines of 40 halves.
            EXPECT_EQ((planned_local_bytes<Policies::AmdWmmaGfx11, Large>()), std::size_t{30720});
            EXPECT_EQ((planned_local_bytes<Policies::AmdWmmaGfx11, Small>()), std::size_t{20480});
        }

        TEST(Small_MatrixPolicy, TheWindowsAloneArePlannedForABlockLoad)
        {
            // 8 sub-groups each write a fragment of 8 x 16 floats.
            EXPECT_EQ((planned_local_bytes<Policies::IntelXmxBlock2d, Large>()), std::size_t{4096});
        }
    } // namespace Test
} // namespace SushiBLAS
