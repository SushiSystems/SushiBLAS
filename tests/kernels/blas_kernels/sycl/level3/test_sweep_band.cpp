/**************************************************************************/
/* test_sweep_band.cpp                                                    */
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
 * @file test_sweep_band.cpp
 * @brief Tests that the band sweep recovers integer solutions and gives the serial solve's bits.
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
#include <SushiBLAS/arithmetic/accumulator.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/access_brick.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tbsv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/band_sweep_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/in_place_opening.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/sweep_band.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_solve_plan.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_system.hpp>

#include "solve_profiles.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Names the brick of a stored triangle band.
            using BandBrick = Kernels::AccessBrick<Kernels::BandAccess>;

            /** @brief Holds one banded system: its shape, triangle, diagonal and layout. */
            struct BandSystem
            {
                int64_t n = 0;                  /**< Order of A. */
                int64_t k = 0;                  /**< Off-diagonals of the band. */
                int64_t vectors = 1;            /**< Right-hand sides of one batch entry. */
                int64_t batches = 1;            /**< Entries of the batch. */
                Core::Layout layout = Core::Layout::RowMajor; /**< How A and B are stored. */
                bool upper = false;             /**< Whether op(A) is upper triangular. */
                bool unit = false;              /**< Whether the diagonal is taken as one. */
            };

            /** @brief Returns the shape of the system's solve, as the kernels walk it. */
            [[nodiscard]] SK::TriangularSystem shape_of(const BandSystem& system)
            {
                return SK::triangular_system(
                    system.layout, Core::Side::Left, uplo_of(system.upper),
                    Core::Transpose::NoTrans, diag_of(system.unit), system.n, system.vectors,
                    system.k + 1,
                    system.layout == Core::Layout::RowMajor ? system.vectors : system.n);
            }

            /** @brief Returns the plan a 32-wide GPU draws for the system, on any device. */
            template<typename T>
            [[nodiscard]] SK::BandSweepPlan plan_of(const BandSystem& system)
            {
                return SK::plan_band_sweep(gpu_with_local(K_GPU_LOCAL_BYTES), system.n,
                                           system.k, system.vectors * system.batches,
                                           sizeof(Kernels::Accumulator<T>));
            }

            /** @brief Solves @p system by the band sweep on @p b in place; one A serves all. */
            template<typename T, typename Brick>
            void sweep(sycl::queue& queue, const BandSystem& system, Brick brick, const T* a,
                       T* b)
            {
                const SK::TriangularSystem shape = shape_of(system);
                const SK::TriangleOperand<T, Brick> triangle{brick, a, 0, system.n, system.k,
                                                             shape.forward};
                const SK::RightHandSide<T> rhs{b, shape.unknown.row, shape.unknown.col,
                                               system.vectors, system.n * system.vectors,
                                               system.batches, nullptr, 0};
                SK::Detail::sweep_band(queue, plan_of<T>(system), triangle, rhs,
                                       SK::InPlaceOpening<T>{}, SK::RunningSubtraction{}, {})
                    .wait_and_throw();
            }

            /** @brief Returns the brick of the system's stored band. */
            [[nodiscard]] BandBrick band_brick(const BandSystem& system)
            {
                return BandBrick{Kernels::triangle_band_access(system.layout,
                                                               uplo_of(system.upper),
                                                               Core::Transpose::NoTrans, system.k,
                                                               system.k + 1)};
            }

            /**
             * @brief Holds a band whose solutions are integers, and its right-hand sides,
             *        each batch entry's vectors in the system's layout.
             */
            struct IntegerBand
            {
                std::vector<double> band;      /**< A in band storage. */
                std::vector<double> b;         /**< B, every batch entry, in the layout. */
                std::vector<double> solution;  /**< X, stored as B is. */
            };

            /** @brief Builds an integer band: a unit-diagonal A and B = A X for integer X. */
            [[nodiscard]] IntegerBand integer_band(const BandSystem& system)
            {
                const int64_t n = system.n;
                const int64_t k = system.vectors;
                const std::vector<double> dense =
                    band_of(unit_diagonal_matrix<double>(n, 3), n, n, system.k, system.k);
                const std::vector<double> triangle =
                    triangle_of(dense, n, system.upper, system.unit);
                IntegerBand out{to_triangle_band(dense, n, uplo_of(system.upper), system.k,
                                                 system.k + 1, system.layout, 0.0),
                                {}, {}};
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

            /** @brief Solves @p system by the sweep on the test device and returns its X. */
            [[nodiscard]] std::vector<double> swept_solution(const BandSystem& system,
                                                             const IntegerBand& integers)
            {
                sycl::queue& queue = TestEnvironment::queue();
                const SharedArray<double> a(queue, integers.band);
                SharedArray<double> b(queue, integers.b);
                const BandBrick brick = band_brick(system);
                if (system.unit)
                    sweep(queue, system, Kernels::UnitDiagonal<BandBrick>{brick}, a.get(),
                          b.get());
                else
                    sweep(queue, system, brick, a.get(), b.get());
                return b.values();
            }

            /**
             * @brief Returns a FLOAT32 band of order n with k off-diagonals whose terms are not
             *        integers, stored row by row, and its diagonal well above its terms.
             */
            [[nodiscard]] std::vector<float> fractional_band(int64_t n, int64_t k)
            {
                const std::vector<float> values =
                    small_integers<float>(static_cast<std::size_t>(n * n), 11);
                std::vector<float> dense(values.size());
                for (std::size_t i = 0; i < values.size(); ++i)
                    dense[i] = values[i] * 0.37F + 0.11F;
                for (int64_t i = 0; i < n; ++i)
                    dense[static_cast<std::size_t>(i * n + i)] = 7.0F + 0.5F * values[i];
                return band_of(dense, n, n, k, k);
            }
        } // namespace

        /** @brief Names a row after its order, band, triangle, diagonal and layout. */
        static std::string row_name(
            const ::testing::TestParamInfo<std::tuple<int64_t, int64_t, bool, bool, bool>>& info)
        {
            return "N" + std::to_string(static_cast<std::size_t>(std::get<0>(info.param))) + "K" +
                   std::to_string(static_cast<std::size_t>(std::get<1>(info.param))) +
                   (std::get<2>(info.param) ? "Upper" : "Lower") +
                   (std::get<3>(info.param) ? "Unit" : "NonUnit") +
                   (std::get<4>(info.param) ? "ColumnMajor" : "RowMajor");
        }

        /// @brief Sweeps one order, band, triangle, diagonal and layout.
        class Medium_SweepBand
            : public ::testing::TestWithParam<std::tuple<int64_t, int64_t, bool, bool, bool>>
        {

        };

        /// @brief Tests that the sweep returns the integer solution its right-hand side came from.
        TEST_P(Medium_SweepBand, RecoversTheIntegerSolution)
        {
            BandSystem system;
            system.n = std::get<0>(GetParam());
            system.k = std::get<1>(GetParam());
            system.upper = std::get<2>(GetParam());
            system.unit = std::get<3>(GetParam());
            system.layout = std::get<4>(GetParam()) ? Core::Layout::ColumnMajor
                                                    : Core::Layout::RowMajor;
            const IntegerBand integers = integer_band(system);

            EXPECT_EQ(swept_solution(system, integers), integers.solution);
        }

        // 40 rows end in a partial window; a band of 37 reaches into two earlier windows.
        INSTANTIATE_TEST_SUITE_P(, Medium_SweepBand,
                                 ::testing::Combine(::testing::Values(int64_t{40}, int64_t{200}),
                                                    ::testing::Values(int64_t{3}, int64_t{37}),
                                                    ::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool()),
                                 row_name);

        /// @brief Tests that three vectors of two batch entries each recover their solution.
        TEST(Medium_SweepBandVectors, ThreeVectorsOfTwoBatchEntriesRecoverTheirIntegerSolutions)
        {
            BandSystem system;
            system.n = 150;
            system.k = 20;
            system.vectors = 3;
            system.batches = 2;
            system.layout = Core::Layout::ColumnMajor;
            const IntegerBand integers = integer_band(system);

            EXPECT_EQ(swept_solution(system, integers), integers.solution);
        }

        /// @brief Sweeps one triangle of a fractional FLOAT32 band.
        class Medium_SweepBandBits : public ::testing::TestWithParam<bool>
        {

        };

        /// @brief Tests that the sweep gives the bits the serial single-task solve gives.
        TEST_P(Medium_SweepBandBits, GivesTheSerialSolvesBits)
        {
            BandSystem system;
            system.n = 300;
            system.k = 37;
            system.upper = GetParam();
            sycl::queue& queue = TestEnvironment::queue();
            const std::vector<float> band =
                to_triangle_band(fractional_band(system.n, system.k), system.n,
                                 uplo_of(system.upper), system.k, system.k + 1, system.layout,
                                 0.0F);
            const std::vector<float> rhs =
                small_integers<float>(static_cast<std::size_t>(system.n), 13);
            const SharedArray<float> a(queue, band);
            SharedArray<float> serial(queue, rhs);
            SharedArray<float> swept(queue, rhs);

            SK::tbsv<float>(queue, SK::TriangularSolvePlan{system.n}, system.layout,
                            uplo_of(system.upper), Core::Transpose::NoTrans, Core::Diag::NonUnit,
                            system.n, system.k, a.get(), system.k + 1, serial.get(), 1, nullptr,
                            {})
                .wait_and_throw();
            sweep(queue, system, band_brick(system), a.get(), swept.get());

            EXPECT_EQ(swept.values(), serial.values());
        }

        INSTANTIATE_TEST_SUITE_P(LowerAndUpper, Medium_SweepBandBits, ::testing::Bool());
    } // namespace Test
} // namespace SushiBLAS
