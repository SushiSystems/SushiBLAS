/**************************************************************************/
/* test_matrix_policy_list.cpp                                            */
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
 * @file test_matrix_policy_list.cpp
 * @brief Tests the numbers and the table a list of policies gives the host, on policies of its own.
 * @author Mustafa Garip
 */

#include <array>
#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_architecture.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_facts.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Names a policy of two units. */
            struct First
            {
                /** @brief Holds the facts of the policy. */
                static constexpr Kernels::MatrixPolicyFacts K_FACTS = {750, false, 200, 100};

                /** @brief Holds the units of the policy. */
                static constexpr std::array<Kernels::MatrixPolicyUnit, 2> K_UNITS = {{
                    Kernels::MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm80, true, false},
                    Kernels::MatrixPolicyUnit{Device::MatrixUnit::NvidiaMmaSm75, false, false}
                }};
            };

            /** @brief Names a policy of one unit. */
            struct Second
            {
                /** @brief Holds the facts of the policy. */
                static constexpr Kernels::MatrixPolicyFacts K_FACTS = {0, true, 20, 10};

                /** @brief Holds the units of the policy. */
                static constexpr std::array<Kernels::MatrixPolicyUnit, 1> K_UNITS = {{
                    Kernels::MatrixPolicyUnit{Device::MatrixUnit::IntelXmxSimd16, true, true}
                }};
            };

            /** @brief Names the list under test. */
            using Listed = Kernels::MatrixPolicyList<First, Second>;
        } // namespace

        TEST(Small_MatrixPolicyList, APolicyIsNumberedByItsPlace)
        {
            EXPECT_EQ(static_cast<int>(Listed::id_of<First>()), 0);
            EXPECT_EQ(static_cast<int>(Listed::id_of<Second>()), 1);
        }

        TEST(Small_MatrixPolicyList, TheTableHasARowForEachPolicyAndUnitInOrder)
        {
            constexpr auto rows = Listed::rows();

            ASSERT_EQ(rows.size(), std::size_t{3});
            EXPECT_EQ(rows[0].served.unit, Device::MatrixUnit::NvidiaMmaSm80);
            EXPECT_EQ(rows[1].served.unit, Device::MatrixUnit::NvidiaMmaSm75);
            EXPECT_EQ(rows[2].served.unit, Device::MatrixUnit::IntelXmxSimd16);
        }

        TEST(Small_MatrixPolicyList, ARowCarriesTheNumberAndTheFactsOfItsPolicy)
        {
            constexpr auto rows = Listed::rows();

            EXPECT_EQ(rows[2].policy, Listed::id_of<Second>());
            EXPECT_TRUE(rows[2].facts.block_2d_loads);
            EXPECT_EQ(rows[2].facts.small_bytes, std::size_t{10});
        }
    } // namespace Test
} // namespace SushiBLAS
