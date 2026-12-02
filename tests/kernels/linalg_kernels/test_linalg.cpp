/**************************************************************************/
/* test_linalg.cpp                                                        */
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
 * @file test_linalg.cpp
 * @brief Tests that linalg.hpp alone declares the LU factor and solve in the reference and the SYCL
 * kernels.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/linalg_kernels/linalg.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        TEST(Small_LinalgKernels, FactorThenSolveGivesTheSolutionOfAOneByOneSystem)
        {
            std::vector<double> a{4.0};
            std::vector<std::uint32_t> pivots(1);
            std::vector<std::uint32_t> singular(1);
            std::vector<double> x{8.0};

            Kernels::Reference::lu_factor(a.data(), pivots.data(), singular.data(), 1, 1);
            Kernels::Reference::lu_solve(a.data(), pivots.data(), x.data(), 1, 1, 1);

            EXPECT_EQ(x[0], 2.0);
        }

        /** @brief Runs a kernel reached through linalg.hpp on the host CPU queue. */
        class Medium_LinalgKernelsOnDevice : public HostDeviceTest
        {

        };

        TEST_F(Medium_LinalgKernelsOnDevice, FactorLeavesANonSingularOneByOneMatrixUnflagged)
        {
            SharedArray<double> a(queue(), std::vector<double>{4.0});
            SharedArray<std::uint32_t> pivots(queue(), 1);
            SharedArray<std::uint32_t> singular(queue(), std::vector<std::uint32_t>{7u});

            Kernels::SYCL::lu_factor(queue(), a.get(), pivots.get(), singular.get(), 1, 1, {})
                .wait();

            EXPECT_EQ(singular.values()[0], 0u);
            EXPECT_EQ(a.values()[0], 4.0);
        }
    } // namespace Test
} // namespace SushiBLAS
