/**************************************************************************/
/* test_matrix_policy_catalog.cpp                                         */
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
 * @file test_matrix_policy_catalog.cpp
 * @brief Tests that the catalog serves every matrix unit a known architecture has, each policy
 *        once.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_architecture.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_catalog.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/matrix_policy_list.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns how many rows of the table a predicate holds for. */
            template<typename Predicate>
            [[nodiscard]] std::ptrdiff_t rows_where(Predicate predicate)
            {
                const auto& rows = Kernels::K_MATRIX_POLICIES;
                return std::count_if(rows.begin(), rows.end(), predicate);
            }

            /** @brief Returns the known architectures whose matrix unit no row serves. */
            [[nodiscard]] int architectures_without_a_policy()
            {
                int unserved = 0;
                for (int i = 0; i <= static_cast<int>(Device::K_LAST_ARCHITECTURE); ++i)
                {
                    const Device::MatrixUnit unit =
                        Device::matrix_unit_of(static_cast<Device::Architecture>(i), true, true);
                    const bool served = rows_where([&](const Kernels::MatrixPolicyRow& row)
                                                   { return row.served.unit == unit; }) != 0;
                    unserved += unit != Device::MatrixUnit::None && !served ? 1 : 0;
                }
                return unserved;
            }
        } // namespace

        TEST(Small_MatrixPolicyCatalog, EveryMatrixUnitOfAKnownArchitectureHasAPolicy)
        {
            EXPECT_EQ(architectures_without_a_policy(), 0);
        }

        TEST(Small_MatrixPolicyCatalog, AUnitMeetsAPolicyOnce)
        {
            const std::ptrdiff_t pairs = rows_where([](const Kernels::MatrixPolicyRow& row)
            {
                return rows_where([&](const Kernels::MatrixPolicyRow& other)
                {
                    return other.policy == row.policy && other.served.unit == row.served.unit;
                }) == 1;
            });

            EXPECT_EQ(pairs, static_cast<std::ptrdiff_t>(Kernels::K_MATRIX_POLICIES.size()));
        }
    } // namespace Test
} // namespace SushiBLAS
