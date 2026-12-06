/**************************************************************************/
/* test_blocked_substitution.cpp                                          */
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
 * @file test_blocked_substitution.cpp
 * @brief Tests the blocks, launches and order the shared substitution pass driver makes.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_system.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief One launch the driver asked for: a solve or an update, of the steps it names.
        struct Pass
        {
            bool solve = true;  /**< Whether the launch solves a block or updates the rest. */
            int64_t first = 0;  /**< The first step the launch touches. */
            int64_t count = 0;  /**< Steps the launch touches. */

            /** @brief Returns whether two launches are the same. */
            bool operator==(const Pass& other) const
            {
                return solve == other.solve && first == other.first && count == other.count;
            }
        };

        /// @brief Runs the pass driver on the host CPU queue with bricks that record their launches.
        class Medium_SYCLBlockedSubstitution : public HostDeviceTest
        {
            protected:
                /** @brief Runs ten steps in blocks of four in the given direction and reach. */
                std::vector<Pass> run(bool forward, int64_t reach, std::size_t& events)
                {
                    std::vector<Pass> passes;
                    const auto solve = [&](sycl::handler& h, int64_t,
                                           const Kernels::Indexing::StepRange& range)
                    {
                        passes.push_back(Pass{true, range.first, range.last - range.first});
                        h.single_task([]() {});
                    };
                    const auto update = [&](sycl::handler& h, const Kernels::Indexing::StepRange&,
                                            const Kernels::Indexing::TrailingRange& trailing)
                    {
                        passes.push_back(Pass{false, trailing.first, trailing.count});
                        h.single_task([]() {});
                    };
                    const Device::SubmittedEvents submitted =
                        Kernels::SYCL::Detail::substitute_in_blocks(queue(), 4, 3, 10, reach,
                                                                    forward, {}, {}, solve,
                                                                    update);
                    submitted.wait();
                    events = submitted.events().size();
                    return passes;
                }
        };

        /// @brief Tests that a forward solve takes the blocks top down and updates every later step after each one but the last.
        TEST_F(Medium_SYCLBlockedSubstitution, ForwardSolvesTopDownAndUpdatesTheRest)
        {
            std::size_t events = 0;
            const std::vector<Pass> expected{{true, 0, 4}, {false, 4, 6}, {true, 4, 4},
                                             {false, 8, 2}, {true, 8, 2}};

            EXPECT_EQ(run(true, 10, events), expected);
            EXPECT_EQ(events, expected.size());
        }

        /// @brief Tests that a backward solve takes the blocks bottom up.
        TEST_F(Medium_SYCLBlockedSubstitution, BackwardSolvesBottomUp)
        {
            std::size_t events = 0;
            const std::vector<Pass> expected{{true, 8, 2}, {false, 0, 8}, {true, 4, 4},
                                             {false, 0, 4}, {true, 0, 4}};

            EXPECT_EQ(run(false, 10, events), expected);
            EXPECT_EQ(events, expected.size());
        }

        /// @brief Tests that a reach shorter than the rest updates only the steps it reaches.
        TEST_F(Medium_SYCLBlockedSubstitution, AShortReachUpdatesOnlyTheStepsItReaches)
        {
            std::size_t events = 0;
            const std::vector<Pass> expected{{true, 0, 4}, {false, 4, 2}, {true, 4, 4},
                                             {false, 8, 2}, {true, 8, 2}};

            EXPECT_EQ(run(true, 2, events), expected);
            EXPECT_EQ(events, expected.size());
        }
        namespace
        {
            /// @brief Holds the order of the system the launch policies are compared on.
            constexpr int64_t K_GROUP_ORDER = 37;

            /// @brief Holds its right-hand-side vectors.
            constexpr int64_t K_GROUP_VECTORS = 3;

            /// @brief Holds the steps of one block: two whole blocks and a short one.
            constexpr int64_t K_GROUP_BLOCK = 16;

            /** @brief Returns a dense matrix with a dominant diagonal and inexact fractions off it. */
            [[nodiscard]] std::vector<double> fraction_matrix()
            {
                std::vector<double> a(static_cast<std::size_t>(K_GROUP_ORDER * K_GROUP_ORDER));
                for (int64_t i = 0; i < K_GROUP_ORDER; ++i)
                    for (int64_t j = 0; j < K_GROUP_ORDER; ++j)
                        a[static_cast<std::size_t>(i * K_GROUP_ORDER + j)] =
                            (i == j) ? 3.0 + static_cast<double>(i)
                                     : 1.0 / static_cast<double>(1 + i + 2 * j);
                return a;
            }

            /** @brief Returns a right-hand side of thirds, which no step keeps exact. */
            [[nodiscard]] std::vector<double> fraction_right_hand_side()
            {
                std::vector<double> b(static_cast<std::size_t>(K_GROUP_ORDER * K_GROUP_VECTORS));
                for (std::size_t i = 0; i < b.size(); ++i)
                    b[i] = static_cast<double>((i * 7 + 3) % 11) / 3.0 - 1.5;
                return b;
            }
        } // namespace

        /// @brief Solves one system under two launch policies on the host CPU queue.
        class Medium_SYCLGroupSolve : public HostDeviceTest
        {
            protected:
                /** @brief Returns the solution of the system of the given triangle under a policy. */
                template<typename Launcher>
                std::vector<double> solve(bool upper)
                {
                    namespace SK = Kernels::SYCL;
                    const SharedArray<double> a(queue(), fraction_matrix());
                    SharedArray<double> b(queue(), fraction_right_hand_side());
                    const SK::TriangularSystem system = SK::triangular_system(
                        Core::Layout::RowMajor, Core::Side::Left,
                        upper ? Core::Uplo::Upper : Core::Uplo::Lower, Core::Transpose::NoTrans,
                        Core::Diag::NonUnit, K_GROUP_ORDER, K_GROUP_VECTORS, K_GROUP_ORDER,
                        K_GROUP_VECTORS);
                    const SK::RightHandSide<double> rhs{b.get(), system.unknown.row,
                                                        system.unknown.col, system.vectors, 0, 1,
                                                        nullptr, 0};
                    const SK::TriangleOperand<double, Kernels::DenseBrick> triangle{
                        Kernels::DenseBrick{system.coefficient}, a.get(), 0, system.order,
                        system.order, system.forward};

                    SK::Detail::substitute_triangle<Launcher>(
                        queue(), SK::TriangularSolvePlan{K_GROUP_BLOCK}, triangle, false, rhs,
                        SK::ScaledOpening<double>{0.75}, {}).wait();
                    return b.values();
                }
        };

        /// @brief Tests that a forward solve by work-groups gives the bits of the serial solve.
        TEST_F(Medium_SYCLGroupSolve, AForwardGroupSolveGivesTheBitsOfTheSerialSolve)
        {
            EXPECT_EQ(solve<Kernels::SYCL::GroupSolve>(false),
                      solve<Kernels::SYCL::IndexedSolve>(false));
        }

        /// @brief Tests that a backward solve by work-groups gives the bits of the serial solve.
        TEST_F(Medium_SYCLGroupSolve, ABackwardGroupSolveGivesTheBitsOfTheSerialSolve)
        {
            EXPECT_EQ(solve<Kernels::SYCL::GroupSolve>(true),
                      solve<Kernels::SYCL::IndexedSolve>(true));
        }
    } // namespace Test
} // namespace SushiBLAS
