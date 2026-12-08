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
 * @brief Tests the blocks, launches, order and rounding of the shared substitution driver and its launch policies.
 * @author Mustafa Garip
 */

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <random>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include "tolerance.hpp"

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/blocked_substitution.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/product_update.hpp>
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
                    return run_blocks(4, 3, 10, forward, reach, events);
                }

                /** @brief Runs order steps in blocks of width and records each launch the driver asks for. */
                std::vector<Pass> run_blocks(int64_t width, int64_t blocks, int64_t order,
                                             bool forward, int64_t reach, std::size_t& events)
                {
                    std::vector<Pass> passes;
                    const auto solve = [&](sycl::handler& h, int64_t,
                                           const Kernels::Indexing::StepRange& range)
                    {
                        passes.push_back(Pass{true, range.first, range.last - range.first});
                        h.single_task([]() {});
                    };
                    const auto update = [&](const std::vector<sycl::event>& deps,
                                            const Kernels::Indexing::StepRange&,
                                            const Kernels::Indexing::TrailingRange& trailing)
                    {
                        passes.push_back(Pass{false, trailing.first, trailing.count});
                        return Device::SubmittedEvents(queue().submit([&](sycl::handler& h)
                        {
                            h.depends_on(deps);
                            h.single_task([]() {});
                        }));
                    };
                    const Device::SubmittedEvents submitted =
                        Kernels::SYCL::Detail::substitute_in_blocks(queue(), width, blocks, order,
                                                                    reach, forward, {}, {}, solve,
                                                                    update);
                    submitted.wait();
                    events = submitted.events().size();
                    return passes;
                }

                /** @brief Returns the launches a fused one-vector solve of order steps in blocks of width takes. */
                std::size_t fused_launches(int64_t width, int64_t blocks, int64_t order)
                {
                    const auto launch = [](sycl::handler& h, int64_t,
                                           const Kernels::Indexing::StepRange&,
                                           const Kernels::Indexing::StepRange&,
                                           const Kernels::Indexing::TrailingRange&)
                    {
                        h.single_task([]() {});
                    };
                    const Device::SubmittedEvents submitted =
                        Kernels::SYCL::Detail::substitute_fused_blocks(queue(), width, blocks,
                                                                       order, order, true, {}, {},
                                                                       launch);
                    submitted.wait();
                    return submitted.events().size();
                }
        };

        /// @brief Tests that four blocks are solved by halves: two blocks, one update of the last two by them, then two blocks.
        TEST_F(Medium_SYCLBlockedSubstitution, FourBlocksAreSolvedByHalves)
        {
            std::size_t events = 0;
            const std::vector<Pass> expected{{true, 0, 4},  {false, 4, 4}, {true, 4, 4},
                                             {false, 8, 8}, {true, 8, 4},  {false, 12, 4},
                                             {true, 12, 4}};

            EXPECT_EQ(run_blocks(4, 4, 16, true, 16, events), expected);
        }

        /// @brief Tests that the recursive driver takes 63 launches for 32 blocks: 32 solves and 31 updates.
        TEST_F(Medium_SYCLBlockedSubstitution, ThirtyTwoBlocksTakeSixtyThreeLaunchesUnfused)
        {
            std::size_t events = 0;
            static_cast<void>(run_blocks(4, 32, 128, true, 128, events));

            EXPECT_EQ(events, std::size_t{63});
        }

        /// @brief Tests that a fused one-vector solve of 32 blocks takes 32 launches.
        TEST_F(Medium_SYCLBlockedSubstitution, AFusedSolveOfThirtyTwoBlocksTakesThirtyTwoLaunches)
        {
            EXPECT_EQ(fused_launches(4, 32, 128), std::size_t{32});
        }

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

                    SK::Detail::substitute_triangle<Launcher, SK::IndexedUpdate>(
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

        namespace
        {
            /// @brief Holds the order of the systems the update policies are compared on.
            constexpr int64_t K_UPDATE_ORDER = 37;

            /// @brief Holds their right-hand-side vectors.
            constexpr int64_t K_UPDATE_VECTORS = 5;

            /// @brief Holds the entries of their batch.
            constexpr int64_t K_UPDATE_BATCH = 2;

            /** @brief Holds the flags of one system the update policies are compared on. */
            struct UpdateCase
            {
                Core::Side side;        /**< Which side op(A) multiplies X from. */
                Core::Uplo uplo;        /**< The stored triangle. */
                Core::Transpose trans;  /**< The transpose of A. */
                Core::Diag diag;        /**< Whether the diagonal is one and never read. */
            };

            /**
             * @brief Returns the batch of dense matrices with one on the diagonal and -1, 0 or 1
             *        off it, so every partial sum of the solve is exact in double.
             */
            [[nodiscard]] std::vector<double> integer_matrices()
            {
                const int64_t size = K_UPDATE_ORDER * K_UPDATE_ORDER;
                std::vector<double> a(static_cast<std::size_t>(K_UPDATE_BATCH * size));
                for (int64_t e = 0; e < K_UPDATE_BATCH; ++e)
                    for (int64_t i = 0; i < K_UPDATE_ORDER; ++i)
                        for (int64_t j = 0; j < K_UPDATE_ORDER; ++j)
                            a[static_cast<std::size_t>(e * size + i * K_UPDATE_ORDER + j)] =
                                (i == j) ? 1.0 : static_cast<double>((i + 2 * j + e) % 3 - 1);
                return a;
            }

            /** @brief Returns the batch of right-hand sides of small integers. */
            [[nodiscard]] std::vector<double> integer_right_hand_sides()
            {
                std::vector<double> b(
                    static_cast<std::size_t>(K_UPDATE_BATCH * K_UPDATE_ORDER * K_UPDATE_VECTORS));
                for (std::size_t i = 0; i < b.size(); ++i)
                    b[i] = static_cast<double>((i * 5 + 1) % 7) - 3.0;
                return b;
            }
        } // namespace

        /// @brief Solves one batch of systems under two update launch policies on the host CPU queue.
        class Medium_SYCLProductUpdate : public HostDeviceTest
        {
            protected:
                /** @brief Returns the solution of the batch the flags name under an update policy. */
                template<typename UpdateLauncher>
                std::vector<double> solve(const UpdateCase& flags)
                {
                    namespace SK = Kernels::SYCL;
                    const bool left = (flags.side == Core::Side::Left);
                    const int64_t m = left ? K_UPDATE_ORDER : K_UPDATE_VECTORS;
                    const int64_t n = left ? K_UPDATE_VECTORS : K_UPDATE_ORDER;
                    const SharedArray<double> a(queue(), integer_matrices());
                    SharedArray<double> b(queue(), integer_right_hand_sides());
                    const SK::TriangularSystem system =
                        SK::triangular_system(Core::Layout::RowMajor, flags.side, flags.uplo,
                                              flags.trans, flags.diag, m, n, K_UPDATE_ORDER, n);
                    const SK::RightHandSide<double> rhs{b.get(), system.unknown.row,
                                                        system.unknown.col, system.vectors, m * n,
                                                        K_UPDATE_BATCH, nullptr, 0};
                    const SK::TriangleOperand<double, Kernels::DenseBrick> triangle{
                        Kernels::DenseBrick{system.coefficient}, a.get(),
                        K_UPDATE_ORDER * K_UPDATE_ORDER, system.order, system.order,
                        system.forward};

                    SK::Detail::substitute_triangle<SK::IndexedSolve, UpdateLauncher>(
                        queue(), SK::TriangularSolvePlan{K_GROUP_BLOCK}, triangle,
                        system.unit_diag, rhs, SK::ScaledOpening<double>{0.75}, {}).wait();
                    return b.values();
                }

                /** @brief Expects ProductUpdate and IndexedUpdate to give the same solution for the flags. */
                void expect_same_solution(const UpdateCase& flags)
                {
                    EXPECT_EQ(solve<Kernels::SYCL::ProductUpdate>(flags),
                              solve<Kernels::SYCL::IndexedUpdate>(flags));
                }
        };

        /// @brief Tests that a forward solve updated by products gives the solution of the per-unknown update.
        TEST_F(Medium_SYCLProductUpdate, AForwardProductUpdateGivesThePerUnknownSolution)
        {
            expect_same_solution(UpdateCase{Core::Side::Left, Core::Uplo::Lower,
                                            Core::Transpose::NoTrans, Core::Diag::NonUnit});
        }

        /// @brief Tests that a backward solve updated by products gives the solution of the per-unknown update.
        TEST_F(Medium_SYCLProductUpdate, ABackwardProductUpdateGivesThePerUnknownSolution)
        {
            expect_same_solution(UpdateCase{Core::Side::Left, Core::Uplo::Upper,
                                            Core::Transpose::NoTrans, Core::Diag::NonUnit});
        }

        /// @brief Tests that a right-side solve updated by products gives the solution of the per-unknown update.
        TEST_F(Medium_SYCLProductUpdate, ARightSideProductUpdateGivesThePerUnknownSolution)
        {
            expect_same_solution(UpdateCase{Core::Side::Right, Core::Uplo::Lower,
                                            Core::Transpose::NoTrans, Core::Diag::NonUnit});
        }

        /// @brief Tests that a transposed solve updated by products gives the solution of the per-unknown update.
        TEST_F(Medium_SYCLProductUpdate, ATransposedProductUpdateGivesThePerUnknownSolution)
        {
            expect_same_solution(UpdateCase{Core::Side::Left, Core::Uplo::Lower,
                                            Core::Transpose::Trans, Core::Diag::NonUnit});
        }

        /// @brief Tests that a unit-diagonal solve updated by products gives the solution of the per-unknown update.
        TEST_F(Medium_SYCLProductUpdate, AUnitDiagonalProductUpdateGivesThePerUnknownSolution)
        {
            expect_same_solution(UpdateCase{Core::Side::Right, Core::Uplo::Upper,
                                            Core::Transpose::Trans, Core::Diag::Unit});
        }

        namespace
        {
            /// @brief Holds the order of the systems the lane solve is compared on.
            constexpr int64_t K_LANE_ORDER = 37;

            /// @brief Holds the vector counts and flags of one lane-solve row.
            using LaneRow = std::tuple<int64_t, Core::Layout, Core::Side, Core::Uplo, Core::Diag>;

            /** @brief Returns count inexact fractions, so no step of a solve keeps them exact. */
            [[nodiscard]] std::vector<double> fractions(std::size_t count)
            {
                std::vector<double> b(count);
                for (std::size_t i = 0; i < b.size(); ++i)
                    b[i] = static_cast<double>((i * 7 + 3) % 11) / 3.0 - 1.5;
                return b;
            }

            /** @brief Returns a dense order x order matrix with a dominant diagonal and inexact fractions off it. */
            [[nodiscard]] std::vector<double> fraction_matrix_of(int64_t order)
            {
                std::vector<double> a(static_cast<std::size_t>(order * order));
                for (int64_t i = 0; i < order; ++i)
                    for (int64_t j = 0; j < order; ++j)
                        a[static_cast<std::size_t>(i * order + j)] =
                            (i == j) ? 3.0 + static_cast<double>(i)
                                     : 1.0 / static_cast<double>(1 + i + 2 * j);
                return a;
            }
        } // namespace

        /// @brief Solves one system by LaneSolve and by IndexedSolve on the host CPU queue, one row at a time.
        class Medium_SYCLLaneSolve : public HostDeviceTest, public ::testing::WithParamInterface<LaneRow>
        {
            protected:
                /** @brief Returns the solution of the row's system under a solve policy, in blocks of K_GROUP_BLOCK. */
                template<typename Launcher>
                std::vector<double> solve()
                {
                    namespace SK = Kernels::SYCL;
                    const auto [vectors, layout, side, uplo, diag] = GetParam();
                    const bool left = (side == Core::Side::Left);
                    const int64_t m = left ? K_LANE_ORDER : vectors;
                    const int64_t n = left ? vectors : K_LANE_ORDER;
                    const int64_t ldb = (layout == Core::Layout::RowMajor) ? n : m;
                    const SharedArray<double> a(queue(), fraction_matrix_of(K_LANE_ORDER));
                    SharedArray<double> b(queue(), fractions(static_cast<std::size_t>(m * n)));
                    const SK::TriangularSystem system = SK::triangular_system(
                        layout, side, uplo, Core::Transpose::NoTrans, diag, m, n, K_LANE_ORDER,
                        ldb);
                    const SK::RightHandSide<double> rhs{b.get(), system.unknown.row,
                                                        system.unknown.col, system.vectors, 0, 1,
                                                        nullptr, 0};
                    const SK::TriangleOperand<double, Kernels::DenseBrick> triangle{
                        Kernels::DenseBrick{system.coefficient}, a.get(), 0, system.order,
                        system.order, system.forward};

                    SK::Detail::substitute_triangle<Launcher, SK::IndexedUpdate>(
                        queue(), SK::TriangularSolvePlan{K_GROUP_BLOCK}, triangle,
                        system.unit_diag, rhs, SK::ScaledOpening<double>{0.75}, {}).wait();
                    return b.values();
                }
        };

        /// @brief Tests that a block solve by lanes, a work-item per vector, gives the bits of the serial solve.
        TEST_P(Medium_SYCLLaneSolve, ALaneSolveGivesTheBitsOfTheSerialSolve)
        {
            EXPECT_EQ(solve<Kernels::SYCL::LaneSolve>(), solve<Kernels::SYCL::IndexedSolve>());
        }

        // 33 and 4097 vectors leave the last work-group of 32 or 64 lanes one active lane.
        INSTANTIATE_TEST_SUITE_P(
            VectorsAndFlags, Medium_SYCLLaneSolve,
            ::testing::Combine(::testing::Values(int64_t{32}, int64_t{33}, int64_t{64},
                                                 int64_t{4097}),
                               ::testing::Values(Core::Layout::RowMajor, Core::Layout::ColumnMajor),
                               ::testing::Values(Core::Side::Left, Core::Side::Right),
                               ::testing::Values(Core::Uplo::Lower, Core::Uplo::Upper),
                               ::testing::Values(Core::Diag::NonUnit, Core::Diag::Unit)));

        namespace
        {
            /// @brief Holds the block width the ragged orders are cut into.
            constexpr int64_t K_RAGGED_BLOCK = 128;

            /// @brief Holds the right-hand-side vectors of the ragged systems.
            constexpr int64_t K_RAGGED_VECTORS = 3;

            /// @brief Holds the order and triangle of one ragged system.
            using RaggedRow = std::tuple<int64_t, Core::Uplo>;
        } // namespace

        /// @brief Solves a ragged system in blocks under a solve policy and unblocked, on the host CPU queue.
        class Medium_SYCLRaggedSolve : public HostDeviceTest, public ::testing::WithParamInterface<RaggedRow>
        {
            protected:
                /** @brief Returns the solution of the row's system in blocks of block under a solve policy. */
                template<typename Launcher>
                std::vector<double> solve(int64_t block)
                {
                    namespace SK = Kernels::SYCL;
                    const auto [order, uplo] = GetParam();
                    const SharedArray<double> a(queue(), fraction_matrix_of(order));
                    SharedArray<double> b(
                        queue(), fractions(static_cast<std::size_t>(order * K_RAGGED_VECTORS)));
                    const SK::TriangularSystem system = SK::triangular_system(
                        Core::Layout::RowMajor, Core::Side::Left, uplo, Core::Transpose::NoTrans,
                        Core::Diag::NonUnit, order, K_RAGGED_VECTORS, order, K_RAGGED_VECTORS);
                    const SK::RightHandSide<double> rhs{b.get(), system.unknown.row,
                                                        system.unknown.col, system.vectors, 0, 1,
                                                        nullptr, 0};
                    const SK::TriangleOperand<double, Kernels::DenseBrick> triangle{
                        Kernels::DenseBrick{system.coefficient}, a.get(), 0, system.order,
                        system.order, system.forward};

                    SK::Detail::substitute_triangle<Launcher, SK::IndexedUpdate>(
                        queue(), SK::TriangularSolvePlan{block}, triangle, false, rhs,
                        SK::ScaledOpening<double>{0.75}, {}).wait();
                    return b.values();
                }
        };

        /// @brief Tests that the recursive blocked solve under the per-unknown update gives the bits of the unblocked solve.
        TEST_P(Medium_SYCLRaggedSolve, TheRecursiveSolveGivesTheBitsOfTheUnblockedSolve)
        {
            EXPECT_EQ(solve<Kernels::SYCL::IndexedSolve>(K_RAGGED_BLOCK),
                      solve<Kernels::SYCL::IndexedSolve>(std::get<0>(GetParam())));
        }

        /// @brief Tests that the staged group solve gives the bits of the unblocked serial solve on a ragged order.
        TEST_P(Medium_SYCLRaggedSolve, TheStagedGroupSolveGivesTheBitsOfTheUnblockedSolve)
        {
            EXPECT_EQ(solve<Kernels::SYCL::GroupSolve>(K_RAGGED_BLOCK),
                      solve<Kernels::SYCL::IndexedSolve>(std::get<0>(GetParam())));
        }

        /// @brief Tests that the lane solve gives the bits of the unblocked serial solve on a ragged order.
        TEST_P(Medium_SYCLRaggedSolve, TheLaneSolveGivesTheBitsOfTheUnblockedSolve)
        {
            EXPECT_EQ(solve<Kernels::SYCL::LaneSolve>(K_RAGGED_BLOCK),
                      solve<Kernels::SYCL::IndexedSolve>(std::get<0>(GetParam())));
        }

        INSTANTIATE_TEST_SUITE_P(
            Orders, Medium_SYCLRaggedSolve,
            ::testing::Combine(::testing::Values(int64_t{129}, int64_t{257}, int64_t{1000}),
                               ::testing::Values(Core::Uplo::Lower, Core::Uplo::Upper)));

        namespace
        {
            /// @brief Fuses every one-vector solve, whatever the device.
            struct AlwaysFuse
            {
                /** @brief Returns true. */
                [[nodiscard]] static bool fuses(const Device::Profile&, int64_t, int64_t, int64_t,
                                                std::size_t, std::size_t) noexcept
                {
                    return true;
                }
            };

            /// @brief Holds the band width of the band triangles: wider than one block.
            constexpr int64_t K_FUSED_BAND = 150;

            /// @brief Holds the order, triangle and diagonal of one fused-solve row.
            using FusedRow = std::tuple<int64_t, Core::Uplo, Core::Diag>;

            /**
             * @brief Returns the storage of a triangle read through brick: a dominant diagonal and
             *        inexact fractions at every element the brick's windows hold.
             */
            template<typename Brick>
            [[nodiscard]] std::vector<double> stored_through(const Brick& brick, int64_t order,
                                                             std::size_t size)
            {
                std::vector<double> stored(size, 0.0);
                for (int64_t r = 0; r < order; ++r)
                {
                    const auto window = brick.window(r, order);
                    for (int64_t c = window.first; c < window.last(); ++c)
                        stored[static_cast<std::size_t>(brick.index(r, c))] =
                            (r == c) ? 3.0 + static_cast<double>(r)
                                     : 1.0 / static_cast<double>(1 + r + 2 * c);
                }
                return stored;
            }
        } // namespace

        /// @brief Solves one vector in blocks with the update fused into the next solve, and unblocked, on the host CPU queue.
        class Medium_SYCLFusedSolve : public HostDeviceTest, public ::testing::WithParamInterface<FusedRow>
        {
            protected:
                /** @brief Returns x solved in place against the triangle brick reads, in blocks of block under an update policy. */
                template<typename UpdateLauncher, typename Brick>
                std::vector<double> solve(const Brick& brick, bool forward, int64_t reach,
                                          std::size_t size, int64_t block)
                {
                    namespace SK = Kernels::SYCL;
                    const int64_t order = std::get<0>(GetParam());
                    const bool unit = (std::get<2>(GetParam()) == Core::Diag::Unit);
                    const SharedArray<double> a(queue(), stored_through(brick, order, size));
                    SharedArray<double> x(queue(), fractions(static_cast<std::size_t>(order)));
                    const SK::RightHandSide<double> rhs{x.get(), 1, 0, 1, 0, 1, nullptr, 0};
                    const SK::TriangleOperand<double, Brick> triangle{brick, a.get(), 0, order,
                                                                      reach, forward};

                    SK::Detail::substitute_triangle<SK::SingleTaskSolve, UpdateLauncher>(
                        queue(), SK::TriangularSolvePlan{block}, triangle, unit, rhs,
                        SK::InPlaceOpening<double>{}, {}).wait();
                    return x.values();
                }

                /** @brief Expects the fused blocked solve against brick to give the bits of the unblocked one. */
                template<typename Brick>
                void expect_unblocked_bits(const Brick& brick, bool forward, int64_t reach,
                                           std::size_t size)
                {
                    namespace SK = Kernels::SYCL;
                    const int64_t order = std::get<0>(GetParam());
                    EXPECT_EQ((solve<SK::FusedVectorUpdate<SK::IndexedUpdate, AlwaysFuse>>(
                                  brick, forward, reach, size, K_RAGGED_BLOCK)),
                              solve<SK::IndexedUpdate>(brick, forward, reach, size, order));
                }
        };

        /// @brief Tests that a fused dense one-vector solve gives the bits of the unblocked solve.
        TEST_P(Medium_SYCLFusedSolve, AFusedDenseSolveGivesTheBitsOfTheUnblockedSolve)
        {
            const auto [order, uplo, diag] = GetParam();
            const Kernels::SYCL::TriangularSystem system = Kernels::SYCL::triangular_system(
                Core::Layout::RowMajor, Core::Side::Left, uplo, Core::Transpose::NoTrans, diag,
                order, 1, order, 1);
            expect_unblocked_bits(Kernels::DenseBrick{system.coefficient}, system.forward, order,
                                  static_cast<std::size_t>(order * order));
        }

        /// @brief Tests that a fused band one-vector solve, its band wider than a block, gives the bits of the unblocked solve.
        TEST_P(Medium_SYCLFusedSolve, AFusedBandSolveGivesTheBitsOfTheUnblockedSolve)
        {
            const auto [order, uplo, diag] = GetParam();
            const Kernels::BandBrick brick{Kernels::triangle_band_access(
                Core::Layout::ColumnMajor, uplo, Core::Transpose::NoTrans, K_FUSED_BAND,
                K_FUSED_BAND + 1)};
            expect_unblocked_bits(brick, !brick.stores_upper(), K_FUSED_BAND,
                                  static_cast<std::size_t>((K_FUSED_BAND + 1) * order));
        }

        /// @brief Tests that a fused packed one-vector solve gives the bits of the unblocked solve.
        TEST_P(Medium_SYCLFusedSolve, AFusedPackedSolveGivesTheBitsOfTheUnblockedSolve)
        {
            const auto [order, uplo, diag] = GetParam();
            const Kernels::PackedAccess access =
                Kernels::packed_access(Core::Layout::RowMajor, uplo, Core::Transpose::NoTrans, order);
            expect_unblocked_bits(Kernels::AccessBrick<Kernels::PackedAccess>{access},
                                  !access.is_upper(), order,
                                  static_cast<std::size_t>(order * (order + 1) / 2));
        }

        INSTANTIATE_TEST_SUITE_P(
            OrdersAndFlags, Medium_SYCLFusedSolve,
            ::testing::Combine(::testing::Values(int64_t{129}, int64_t{257}, int64_t{1000}),
                               ::testing::Values(Core::Uplo::Lower, Core::Uplo::Upper),
                               ::testing::Values(Core::Diag::NonUnit, Core::Diag::Unit)));

        namespace
        {
            /// @brief Holds the order of the half band systems: two whole blocks of K_RAGGED_BLOCK and a short one.
            constexpr int64_t K_HALF_ORDER = 300;

            /** @brief Returns values rounded to half. */
            [[nodiscard]] std::vector<sycl::half> halves(const std::vector<double>& values)
            {
                std::vector<sycl::half> rounded(values.size());
                for (std::size_t i = 0; i < values.size(); ++i)
                    rounded[i] = static_cast<sycl::half>(static_cast<float>(values[i]));
                return rounded;
            }
        } // namespace

        /// @brief Solves one half band vector through a float workspace the opening launch fills, on the host CPU queue.
        class Medium_SYCLHalfBandSolve : public HostDeviceTest, public ::testing::WithParamInterface<Core::Uplo>
        {
            protected:
                /** @brief Returns the float workspace of the solve in blocks of block under an update policy. */
                template<typename UpdateLauncher>
                std::vector<float> solve(int64_t block)
                {
                    namespace SK = Kernels::SYCL;
                    const Kernels::BandBrick brick{Kernels::triangle_band_access(
                        Core::Layout::ColumnMajor, GetParam(), Core::Transpose::NoTrans,
                        K_FUSED_BAND, K_FUSED_BAND + 1)};
                    const std::size_t size = static_cast<std::size_t>((K_FUSED_BAND + 1) * K_HALF_ORDER);
                    const SharedArray<sycl::half> a(
                        queue(), halves(stored_through(brick, K_HALF_ORDER, size)));
                    SharedArray<sycl::half> x(
                        queue(), halves(fractions(static_cast<std::size_t>(K_HALF_ORDER))));
                    SharedArray<float> work(queue(), static_cast<std::size_t>(K_HALF_ORDER));
                    const SK::RightHandSide<sycl::half> rhs{x.get(), 1, 0, 1, 0, 1, work.get(), 0};
                    const SK::TriangleOperand<sycl::half, Kernels::BandBrick> triangle{
                        brick, a.get(), 0, K_HALF_ORDER, K_FUSED_BAND, !brick.stores_upper()};

                    SK::Detail::substitute_triangle<SK::SingleTaskSolve, UpdateLauncher>(
                        queue(), SK::TriangularSolvePlan{block}, triangle, false, rhs,
                        SK::InPlaceOpening<sycl::half>{}, {}).wait();
                    return work.values();
                }
        };

        /// @brief Tests that a fused half band solve, its opening a launch of its own, gives the bits of the unblocked solve.
        TEST_P(Medium_SYCLHalfBandSolve, AFusedSolveAfterTheOpeningLaunchGivesTheBitsOfTheUnblockedSolve)
        {
            namespace SK = Kernels::SYCL;
            EXPECT_EQ((solve<SK::FusedVectorUpdate<SK::IndexedUpdate, AlwaysFuse>>(K_RAGGED_BLOCK)),
                      solve<SK::IndexedUpdate>(K_HALF_ORDER));
        }

        /// @brief Tests that an unfused half band solve, its opening a launch of its own, gives the bits of the unblocked solve.
        TEST_P(Medium_SYCLHalfBandSolve, AnUnfusedSolveAfterTheOpeningLaunchGivesTheBitsOfTheUnblockedSolve)
        {
            namespace SK = Kernels::SYCL;
            EXPECT_EQ(solve<SK::IndexedUpdate>(K_RAGGED_BLOCK), solve<SK::IndexedUpdate>(K_HALF_ORDER));
        }

        INSTANTIATE_TEST_SUITE_P(Triangles, Medium_SYCLHalfBandSolve,
                                 ::testing::Values(Core::Uplo::Lower, Core::Uplo::Upper));

        namespace
        {
            /// @brief Holds the order of the system the recursive product update is measured on.
            constexpr int64_t K_ROUNDED_ORDER = 257;

            /// @brief Holds its right-hand-side vectors: enough for the product update.
            constexpr int64_t K_ROUNDED_VECTORS = Kernels::SYCL::K_PRODUCT_UPDATE_VECTORS;

            /// @brief Holds the block width it is cut into: a ragged recursion of 17 blocks.
            constexpr int64_t K_ROUNDED_BLOCK = 16;

            /// @brief Holds the seed of its random data.
            constexpr unsigned K_ROUNDED_SEED = 20261207u;

            /** @brief Returns a random lower triangle, row by row: pivots in [1, 2), the rest in [-1, 1). */
            [[nodiscard]] std::vector<float> random_lower_triangle()
            {
                std::mt19937 engine(K_ROUNDED_SEED);
                std::uniform_real_distribution<float> off(-1.0f, 1.0f);
                std::uniform_real_distribution<float> pivot(1.0f, 2.0f);
                std::vector<float> t(static_cast<std::size_t>(K_ROUNDED_ORDER * K_ROUNDED_ORDER),
                                     0.0f);
                for (int64_t i = 0; i < K_ROUNDED_ORDER; ++i)
                    for (int64_t j = 0; j <= i; ++j)
                        t[static_cast<std::size_t>(i * K_ROUNDED_ORDER + j)] =
                            (i == j) ? pivot(engine) : off(engine);
                return t;
            }

            /** @brief Returns a random right-hand side in [-1, 1), steps by vectors, row by row. */
            [[nodiscard]] std::vector<float> random_right_hand_side()
            {
                std::mt19937 engine(K_ROUNDED_SEED + 1u);
                std::uniform_real_distribution<float> value(-1.0f, 1.0f);
                std::vector<float> b(static_cast<std::size_t>(K_ROUNDED_ORDER * K_ROUNDED_VECTORS));
                for (float& element : b)
                    element = value(engine);
                return b;
            }

            /**
             * @brief Returns the largest ratio, over every unknown, of the residual |b - T x|
             *        to the bound K_ROUNDED_ORDER * u * (|T| |x|) of substitution.
             * @param t The lower triangle, row by row; x and b are steps by vectors, row by row.
             */
            [[nodiscard]] TestSupport::ErrorRatio worst_residual(const std::vector<float>& t,
                                                                 const std::vector<float>& x,
                                                                 const std::vector<float>& b)
            {
                TestSupport::ErrorRatio worst;
                for (int64_t i = 0; i < K_ROUNDED_ORDER; ++i)
                    for (int64_t v = 0; v < K_ROUNDED_VECTORS; ++v)
                    {
                        double product = 0.0;
                        double magnitude = 0.0;
                        for (int64_t j = 0; j <= i; ++j)
                        {
                            const double term =
                                static_cast<double>(t[static_cast<std::size_t>(i * K_ROUNDED_ORDER + j)]) *
                                static_cast<double>(x[static_cast<std::size_t>(j * K_ROUNDED_VECTORS + v)]);
                            product += term;
                            magnitude += std::fabs(term);
                        }
                        const TestSupport::ErrorRatio measured = TestSupport::measure_sum_error<float>(
                            product,
                            static_cast<double>(b[static_cast<std::size_t>(i * K_ROUNDED_VECTORS + v)]),
                            magnitude, static_cast<std::size_t>(K_ROUNDED_ORDER));
                        if (!std::isnan(worst.ratio) &&
                            (std::isnan(measured.ratio) || measured.ratio > worst.ratio))
                            worst = measured;
                    }
                return worst;
            }
        } // namespace

        /// @brief Solves random data in FLOAT32 by the recursive solve with product updates on the host CPU queue.
        class Medium_SYCLRecursiveRounding : public HostDeviceTest
        {

        };

        /// @brief Tests that the recursive solve with product updates leaves a residual within the substitution bound n u |T| |x| (Higham, Accuracy and Stability, Theorem 8.5).
        TEST_F(Medium_SYCLRecursiveRounding, AProductUpdatedSolveStaysWithinTheSubstitutionBound)
        {
            namespace SK = Kernels::SYCL;
            const std::vector<float> t = random_lower_triangle();
            const std::vector<float> b = random_right_hand_side();
            const SharedArray<float> a(queue(), t);
            SharedArray<float> x(queue(), b);
            const SK::TriangularSystem system = SK::triangular_system(
                Core::Layout::RowMajor, Core::Side::Left, Core::Uplo::Lower,
                Core::Transpose::NoTrans, Core::Diag::NonUnit, K_ROUNDED_ORDER,
                K_ROUNDED_VECTORS, K_ROUNDED_ORDER, K_ROUNDED_VECTORS);
            const SK::RightHandSide<float> rhs{x.get(), system.unknown.row, system.unknown.col,
                                               system.vectors, 0, 1, nullptr, 0};
            const SK::TriangleOperand<float, Kernels::DenseBrick> triangle{
                Kernels::DenseBrick{system.coefficient}, a.get(), 0, system.order, system.order,
                system.forward};
            SK::Detail::substitute_triangle<SK::IndexedSolve, SK::ProductUpdate>(
                queue(), SK::TriangularSolvePlan{K_ROUNDED_BLOCK}, triangle, false, rhs,
                SK::ScaledOpening<float>{1.0f}, {}).wait();

            EXPECT_TRUE(TestSupport::is_within(worst_residual(t, x.values(), b)));
        }
    } // namespace Test
} // namespace SushiBLAS
