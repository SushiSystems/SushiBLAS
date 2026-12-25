/**************************************************************************/
/* test_lu_blocked.cpp                                                    */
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
 * @file test_lu_blocked.cpp
 * @brief Tests that the blocked LU factor equals the reference bit for bit at narrow panels.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/linalg_kernels/reference/lu.hpp>
#include <SushiBLAS/linalg_kernels/sycl/lu_blocked.hpp>

#include "support/seeded_values.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds how many matrices each test factors. */
            constexpr std::size_t K_BATCH = 3;

            /** @brief Returns a batch whose matrix 1 has a zero column 7, so its step 7 fails. */
            template<typename T>
            std::vector<T> batch_with_a_zero_column(std::size_t n, unsigned seed)
            {
                std::vector<T> a = seeded_values<T>(K_BATCH * n * n, seed);
                for (std::size_t i = 0; i < n; ++i)
                    a[n * n + i * n + 7] = T(0);
                return a;
            }

            /** @brief Holds an order, a panel width and a work-group the blocked factor runs at. */
            struct BlockedRow
            {
                const char* name;   /**< The row's suffix. */
                std::size_t n;      /**< The order of each matrix. */
                std::size_t width;  /**< The columns of a panel. */
                std::size_t group;  /**< The work-items of a matrix. */
            };

            /** @brief Returns whole, short, cut and one-column panels, and the order 256. */
            std::vector<BlockedRow> blocked_rows()
            {
                return {{"ThreePanelsOfFive", 15, 5, 32},
                        {"AShortLastPanel", 13, 5, 64},
                        {"TilesCutByTheEdge", 43, 8, 16},
                        {"PanelsOfOneColumn", 9, 1, 32},
                        {"EightPanelsOfThirtyTwo", 256, 32, 256}};
            }

            /** @brief Expects the blocked factor on @p queue to give the reference's bits. */
            template<typename T>
            void expect_blocked_equals_reference(sycl::queue& queue, const BlockedRow& row)
            {
                std::vector<T> a = batch_with_a_zero_column<T>(row.n, 47);
                std::vector<T> expected = a;
                std::vector<std::uint32_t> expected_pivots(K_BATCH * row.n);
                std::vector<std::uint32_t> expected_singular(K_BATCH);
                Kernels::Reference::lu_factor(expected.data(), expected_pivots.data(),
                                              expected_singular.data(), row.n, K_BATCH);

                SharedArray<T> device_a(queue, a);
                SharedArray<std::uint32_t> pivots(queue, K_BATCH * row.n);
                SharedArray<std::uint32_t> singular(queue, K_BATCH);
                Kernels::SYCL::lu_factor_blocked(queue, device_a.get(), pivots.get(),
                                                 singular.get(), row.n, K_BATCH, row.width,
                                                 row.group, {})
                    .wait();

                EXPECT_EQ(singular.values(), (std::vector<std::uint32_t>{0, 1, 0}));
                EXPECT_EQ(singular.values(), expected_singular);
                EXPECT_EQ(pivots.values(), expected_pivots);
                EXPECT_EQ(device_a.values(), expected);
            }

            /// @brief Names a row, which gtest takes as the test's suffix.
            std::string blocked_row_name(const ::testing::TestParamInfo<BlockedRow>& info)
            {
                return info.param.name;
            }
        } // namespace

        /** @brief Runs the blocked factor on the host CPU queue, one row at a time. */
        class Medium_SYCLLUBlocked : public HostDeviceTest,
                                     public ::testing::WithParamInterface<BlockedRow>
        {

        };

        TEST_P(Medium_SYCLLUBlocked, FactorEqualsTheReferenceWhenStepSevenFindsNoPivot)
        {
            expect_blocked_equals_reference<double>(queue(), GetParam());
        }

        TEST_P(Medium_SYCLLUBlocked, SingleFactorEqualsTheReferenceWhenStepSevenFindsNoPivot)
        {
            expect_blocked_equals_reference<float>(queue(), GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLLUBlocked, ::testing::ValuesIn(blocked_rows()),
                                 blocked_row_name);

        /** @brief Runs the blocked factor on the test device, one row at a time. */
        class Large_SYCLLUBlocked : public ::testing::TestWithParam<BlockedRow>
        {

        };

        TEST_P(Large_SYCLLUBlocked, FactorEqualsTheReferenceWhenStepSevenFindsNoPivot)
        {
            expect_blocked_equals_reference<double>(TestEnvironment::queue(), GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(, Large_SYCLLUBlocked, ::testing::ValuesIn(blocked_rows()),
                                 blocked_row_name);
    } // namespace Test
} // namespace SushiBLAS
