/**************************************************************************/
/* test_sweep_triangle.cpp                                                */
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
 * @file test_sweep_triangle.cpp
 * @brief Tests that the one-launch block sweep recovers the integer solution of a triangle.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/launch/group_tickets.hpp>
#include <SushiBLAS/launch/submitted_events.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/chained_sweep_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/sweep_triangle.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_system.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/unscaled_opening.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds the counter cell and the cells of one solve's tickets. */
            class Cells
            {
                public:
                    /** @brief Allocates zeroed cells for @p flags ready flags. */
                    Cells(sycl::queue& queue, std::size_t flags)
                        : flags_(flags), counter_(queue, std::vector<std::uint32_t>(1, 0U)),
                          cells_(queue, std::vector<std::uint32_t>(flags + 1, 0U))
                    {

                    }

                    /** @brief Returns the cells a sweep borrows. */
                    [[nodiscard]] Launch::TicketCells view()
                    {
                        return Launch::TicketCells{counter_.get(), cells_.get(), flags_};
                    }

                private:
                    std::size_t flags_;                  ///< Ready flags the cells hold.
                    SharedArray<std::uint32_t> counter_; ///< The cell that is zero at a start.
                    SharedArray<std::uint32_t> cells_;   ///< The done count and the flags.
            };

            /** @brief Holds one dense system: its stored triangle and its right-hand sides. */
            struct DenseSystem
            {
                int64_t n = 0;                  /**< Order of A. */
                int64_t vectors = 1;            /**< Right-hand sides of one batch entry. */
                int64_t batches = 1;            /**< Entries of the batch. */
                Core::Layout layout = Core::Layout::RowMajor; /**< How A and B are stored. */
                bool upper = false;             /**< Whether op(A) is upper triangular. */
                bool unit = false;              /**< Whether the diagonal is taken as one. */
            };

            /**
             * @brief Solves @p system by sweep_triangle on @p rhs in place and returns whether
             *        the sweep ran; one A serves every batch entry.
             */
            template<typename Brick>
            [[nodiscard]] bool sweep(sycl::queue& queue, const DenseSystem& system, Brick brick,
                                     const double* a, double* b, Cells& cells)
            {
                const Kernels::SYCL::TriangularSystem shape = Kernels::SYCL::triangular_system(
                    system.layout, Core::Side::Left, uplo_of(system.upper),
                    Core::Transpose::NoTrans, diag_of(system.unit), system.n, system.vectors,
                    system.n, system.layout == Core::Layout::RowMajor ? system.vectors : system.n);
                const Kernels::SYCL::TriangleOperand<double, Brick> triangle{
                    brick, a, 0, shape.order, shape.order, shape.forward};
                const Kernels::SYCL::RightHandSide<double> rhs{
                    b, shape.unknown.row, shape.unknown.col, system.vectors,
                    system.n * system.vectors, system.batches, nullptr, 0};
                const std::optional<Device::SubmittedEvents> swept =
                    Kernels::SYCL::Detail::sweep_triangle(
                        queue, triangle, rhs, Kernels::SYCL::UnscaledOpening<double>{},
                        Kernels::SYCL::RunningSubtraction{}, cells.view(), {});
                if (!swept)
                    return false;
                swept->wait_and_throw();
                return true;
            }

            /** @brief Returns the dense brick of the system's A. */
            [[nodiscard]] Kernels::DenseBrick dense_brick(const DenseSystem& system)
            {
                const Kernels::SYCL::TriangularSystem shape = Kernels::SYCL::triangular_system(
                    system.layout, Core::Side::Left, uplo_of(system.upper),
                    Core::Transpose::NoTrans, diag_of(system.unit), system.n, system.vectors,
                    system.n, system.n);
                return Kernels::DenseBrick{shape.coefficient};
            }

            /**
             * @brief Holds a system whose solutions are integers, and its right-hand sides,
             *        each batch entry's vectors in the system's layout.
             */
            struct IntegerSystem
            {
                std::vector<double> a;         /**< A in the system's layout. */
                std::vector<double> b;         /**< B, every batch entry, in the layout. */
                std::vector<double> solution;  /**< X, stored as B is. */
            };

            /** @brief Builds an integer system: a unit-diagonal A and B = A X for integer X. */
            [[nodiscard]] IntegerSystem integer_system(const DenseSystem& system)
            {
                const int64_t n = system.n;
                const int64_t k = system.vectors;
                const std::vector<double> dense = unit_diagonal_matrix<double>(n, 3);
                const std::vector<double> triangle =
                    triangle_of(dense, n, system.upper, system.unit);
                IntegerSystem out{in_layout(dense, n, n, system.layout), {}, {}};
                for (int64_t batch = 0; batch < system.batches; ++batch)
                {
                    const std::vector<double> x = small_integers<double>(
                        static_cast<std::size_t>(n * k), 5 + static_cast<std::uint32_t>(batch));
                    std::vector<double> bx(static_cast<std::size_t>(n * k));
                    for (int64_t v = 0; v < k; ++v)
                    {
                        std::vector<double> column(static_cast<std::size_t>(n));
                        for (int64_t i = 0; i < n; ++i)
                            column[static_cast<std::size_t>(i)] =
                                x[static_cast<std::size_t>(i * k + v)];
                        const std::vector<double> product =
                            dense_matvec(triangle, n, n, false, 1.0, column, 0.0, column);
                        for (int64_t i = 0; i < n; ++i)
                            bx[static_cast<std::size_t>(i * k + v)] =
                                product[static_cast<std::size_t>(i)];
                    }
                    const std::vector<double> b = in_layout(bx, n, k, system.layout);
                    const std::vector<double> s = in_layout(x, n, k, system.layout);
                    out.b.insert(out.b.end(), b.begin(), b.end());
                    out.solution.insert(out.solution.end(), s.begin(), s.end());
                }
                return out;
            }

            /**
             * @brief Solves @p system by the sweep and returns its X, or nothing when the
             *        device of @p queue cannot sweep it.
             */
            [[nodiscard]] std::optional<std::vector<double>> swept_solution(
                sycl::queue& queue, const DenseSystem& system, Cells& cells,
                const IntegerSystem& integers)
            {
                const SharedArray<double> a(queue, integers.a);
                SharedArray<double> b(queue, integers.b);
                const Kernels::DenseBrick brick = dense_brick(system);
                const bool ran = system.unit
                    ? sweep(queue, system, Kernels::UnitDiagonal<Kernels::DenseBrick>{brick},
                            a.get(), b.get(), cells)
                    : sweep(queue, system, brick, a.get(), b.get(), cells);
                if (!ran)
                    return std::nullopt;
                return b.values();
            }

            /** @brief Returns the flags the system's sweep may take. */
            [[nodiscard]] std::size_t flags_of(const DenseSystem& system)
            {
                return Kernels::SYCL::chained_sweep_flag_bound(system.n, system.vectors,
                                                               system.batches);
            }
        } // namespace

        /** @brief Names a row after its order, triangle, diagonal and layout. */
        static std::string row_name(
            const ::testing::TestParamInfo<std::tuple<int64_t, bool, bool, bool>>& info)
        {
            return "N" + std::to_string(static_cast<std::size_t>(std::get<0>(info.param))) +
                   (std::get<1>(info.param) ? "Upper" : "Lower") +
                   (std::get<2>(info.param) ? "Unit" : "NonUnit") +
                   (std::get<3>(info.param) ? "ColumnMajor" : "RowMajor");
        }

        /// @brief Sweeps one order, triangle, diagonal and layout.
        class Medium_SweepTriangle
            : public ::testing::TestWithParam<std::tuple<int64_t, bool, bool, bool>>
        {

        };

        /// @brief Tests that the sweep returns the integer solution its right-hand side came from.
        TEST_P(Medium_SweepTriangle, RecoversTheIntegerSolution)
        {
            DenseSystem system;
            system.n = std::get<0>(GetParam());
            system.upper = std::get<1>(GetParam());
            system.unit = std::get<2>(GetParam());
            system.layout = std::get<3>(GetParam()) ? Core::Layout::ColumnMajor
                                                    : Core::Layout::RowMajor;
            const IntegerSystem integers = integer_system(system);
            Cells cells(TestEnvironment::queue(), flags_of(system));

            const std::optional<std::vector<double>> solved =
                swept_solution(TestEnvironment::queue(), system, cells, integers);

            if (!solved)
                GTEST_SKIP() << "the device cannot run the block sweep";
            EXPECT_EQ(*solved, integers.solution);
        }

        // 40 fits one block; 200 leaves a partial last chunk and a partial last block.
        INSTANTIATE_TEST_SUITE_P(, Medium_SweepTriangle,
                                 ::testing::Combine(::testing::Values(int64_t{40}, int64_t{200}),
                                                    ::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool()),
                                 row_name);

        /// @brief Tests that twenty vectors of two batch entries each recover their solution.
        TEST(Medium_SweepTriangleVectors,
             TwentyVectorsOfTwoBatchEntriesRecoverTheirIntegerSolutions)
        {
            DenseSystem system;
            system.n = 150;
            system.vectors = 20;
            system.batches = 2;
            system.layout = Core::Layout::ColumnMajor;
            const IntegerSystem integers = integer_system(system);
            Cells cells(TestEnvironment::queue(), flags_of(system));

            const std::optional<std::vector<double>> solved =
                swept_solution(TestEnvironment::queue(), system, cells, integers);

            if (!solved)
                GTEST_SKIP() << "the device cannot run the block sweep";
            EXPECT_EQ(*solved, integers.solution);
        }

        /// @brief Tests that a second solve on cells the first left behind recovers its solution.
        TEST(Medium_SweepTriangleVectors, ASecondSolveOnTheSameCellsRecoversItsSolution)
        {
            DenseSystem system;
            system.n = 200;
            const IntegerSystem integers = integer_system(system);
            Cells cells(TestEnvironment::queue(), flags_of(system));
            if (!swept_solution(TestEnvironment::queue(), system, cells, integers))
                GTEST_SKIP() << "the device cannot run the block sweep";

            const std::optional<std::vector<double>> solved =
                swept_solution(TestEnvironment::queue(), system, cells, integers);

            ASSERT_TRUE(solved.has_value());
            EXPECT_EQ(*solved, integers.solution);
        }
    } // namespace Test
} // namespace SushiBLAS
