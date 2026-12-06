/**************************************************************************/
/* test_trsv.cpp                                                          */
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
 * @file test_trsv.cpp
 * @brief Tests the SYCL TRSV kernel against integer systems with a known solution.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_kernels/sycl/level2/trsv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Holds the value written between the elements of a strided x.
            constexpr double K_GAP = 77.0;

            /// @brief Holds an order the device solves in one block.
            constexpr int64_t K_UNBLOCKED_ORDER = 40;

            /// @brief Holds an order above twice the CPU and GPU block, which the device cuts into blocks.
            constexpr int64_t K_BLOCKED_ORDER = 1100;

            /// @brief Returns values spread increment apart, with K_GAP in every element between.
            std::vector<double> spaced(const std::vector<double>& values, int64_t increment)
            {
                const std::size_t step = static_cast<std::size_t>(increment);
                std::vector<double> out((values.size() - 1) * step + 1, K_GAP);
                for (std::size_t i = 0; i < values.size(); ++i)
                    out[i * step] = values[i];
                return out;
            }
        } // namespace

        /// @brief Names a row after its order, triangle, diagonal and increment.
        static std::string row_name(
            const ::testing::TestParamInfo<std::tuple<int64_t, bool, bool, int64_t>>& info)
        {
            return "N" + std::to_string(static_cast<std::size_t>(std::get<0>(info.param))) +
                   (std::get<1>(info.param) ? "Upper" : "Lower") +
                   (std::get<2>(info.param) ? "Unit" : "NonUnit") + "Inc" +
                   std::to_string(static_cast<std::size_t>(std::get<3>(info.param)));
        }

        /// @brief Runs trsv on the host CPU queue, one order, triangle, diagonal and increment at a time.
        class Medium_SYCLTrsv
            : public HostDeviceTest,
              public ::testing::WithParamInterface<std::tuple<int64_t, bool, bool, int64_t>>
        {

        };

        /**
         * @brief Tests that the SYCL trsv returns the integer solution a right-hand side was built
         *        from, and writes nothing between the elements of x.
         */
        TEST_P(Medium_SYCLTrsv, RecoversTheIntegerSolution)
        {
            const int64_t n = std::get<0>(GetParam());
            const bool upper = std::get<1>(GetParam());
            const bool unit = std::get<2>(GetParam());
            const int64_t incx = std::get<3>(GetParam());
            // A unit diagonal keeps every substitution exact in integers.
            const std::vector<double> a = unit_diagonal_matrix<double>(n, 1);
            const std::vector<double> solution = small_integers<double>(static_cast<std::size_t>(n), 2);
            const std::vector<double> b = dense_matvec(triangle_of(a, n, upper, unit), n, n, false,
                                                       1.0, solution, 0.0, solution);
            const SharedArray<double> device_a(queue(), a);
            SharedArray<double> device_x(queue(), spaced(b, incx));
            SharedArray<Kernels::Accumulator<double>> work(
                queue(), static_cast<std::size_t>((n - 1) * incx + 1));

            Kernels::SYCL::trsv<double>(queue(), Core::Layout::RowMajor, uplo_of(upper),
                                        Core::Transpose::NoTrans, diag_of(unit), n, device_a.get(),
                                        n, device_x.get(), incx, work.get(), {}).wait();

            EXPECT_EQ(device_x.values(), spaced(solution, incx));
        }

        /// @brief Runs the plan trsv takes on the host CPU queue.
        class Medium_SYCLTrsvPlan : public HostDeviceTest
        {

        };

        /// @brief Tests that the queue solves the smaller order of the rows in one block and cuts the larger one.
        TEST_F(Medium_SYCLTrsvPlan, TheOrdersFallOnBothSidesOfTheBlockWidth)
        {
            const Device::Profile& profile = Device::profile_for(queue());

            EXPECT_EQ(Kernels::SYCL::plan_triangular_solve(profile, K_UNBLOCKED_ORDER, 1)
                          .block_width(K_UNBLOCKED_ORDER),
                      K_UNBLOCKED_ORDER);
            EXPECT_LT(Kernels::SYCL::plan_triangular_solve(profile, K_BLOCKED_ORDER, 1)
                          .block_width(K_BLOCKED_ORDER),
                      K_BLOCKED_ORDER);
        }

        INSTANTIATE_TEST_SUITE_P(OrdersTrianglesDiagonalsAndIncrements, Medium_SYCLTrsv,
                                 ::testing::Combine(::testing::Values(K_UNBLOCKED_ORDER,
                                                                      K_BLOCKED_ORDER),
                                                    ::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Values(int64_t{1}, int64_t{2})),
                                 row_name);
    } // namespace Test
} // namespace SushiBLAS
