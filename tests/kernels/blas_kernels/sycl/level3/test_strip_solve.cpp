/**************************************************************************/
/* test_strip_solve.cpp                                                   */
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
 * @file test_strip_solve.cpp
 * @brief Tests that the strip solve gives the lane solve's bits and recovers integer solutions.
 * @author Mustafa Garip
 */

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/lane_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/right_hand_side.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/running_subtraction.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/strip_solve.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/substitution_block.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangular_system.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/unscaled_opening.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the order of every triangle the tests solve.
            constexpr int64_t K_ORDER = 128;

            /// @brief Holds the right-hand-side vectors of every system the tests solve.
            constexpr int64_t K_VECTORS = 40;

            /** @brief Holds which part of which triangle one block solve covers. */
            struct StripCase
            {
                bool upper = false;                            /**< Whether op(A) is upper. */
                int64_t first = 0;                             /**< First step of the block. */
                int64_t last = K_ORDER;                        /**< One past its last step. */
                Core::Layout layout = Core::Layout::ColumnMajor; /**< How A and B are stored. */
            };

            /** @brief Returns the shape of a case's solve, as the kernels walk it. */
            [[nodiscard]] SK::TriangularSystem shape_of(const StripCase& c)
            {
                return SK::triangular_system(
                    c.layout, Core::Side::Left, uplo_of(c.upper), Core::Transpose::NoTrans,
                    Core::Diag::NonUnit, K_ORDER, K_VECTORS, K_ORDER,
                    c.layout == Core::Layout::RowMajor ? K_VECTORS : K_ORDER);
            }

            /** @brief Solves one block of a case on @p b in place through launch policy P. */
            template<typename Policy, typename T>
            void solve_block(const StripCase& c, const T* a, T* b)
            {
                using Block = SK::Detail::SubstitutionBlock<T, Kernels::DenseBrick,
                                                            SK::UnscaledOpening<T>,
                                                            SK::RunningSubtraction>;
                sycl::queue& queue = TestEnvironment::queue();
                const SK::TriangularSystem shape = shape_of(c);
                const Block block{
                    SK::TriangleOperand<T, Kernels::DenseBrick>{
                        Kernels::DenseBrick{shape.coefficient}, a, 0, K_ORDER, K_ORDER,
                        shape.forward},
                    SK::RightHandSide<T>{b, shape.unknown.row, shape.unknown.col, K_VECTORS, 0, 1,
                                         nullptr, 0},
                    SK::UnscaledOpening<T>{}, SK::RunningSubtraction{}, c.first, c.last, true};
                queue
                    .submit([&](sycl::handler& h)
                            { Policy::launch(h, queue, static_cast<std::size_t>(K_VECTORS),
                                             block); })
                    .wait_and_throw();
            }

            /** @brief Returns a FLOAT32 matrix of K_ORDER whose terms are not integers. */
            [[nodiscard]] std::vector<float> fractional_matrix(Core::Layout layout)
            {
                const std::vector<float> values =
                    small_integers<float>(static_cast<std::size_t>(K_ORDER * K_ORDER), 17);
                std::vector<float> dense(values.size());
                for (std::size_t i = 0; i < values.size(); ++i)
                    dense[i] = values[i] * 0.29F + 0.07F;
                for (int64_t i = 0; i < K_ORDER; ++i)
                    dense[static_cast<std::size_t>(i * K_ORDER + i)] = 9.0F + 0.5F * values[i];
                return in_layout(dense, K_ORDER, K_ORDER, layout);
            }

            /** @brief Returns the X one policy leaves after solving a case's fractional system. */
            template<typename Policy>
            [[nodiscard]] std::vector<float> solved_by(const StripCase& c)
            {
                sycl::queue& queue = TestEnvironment::queue();
                const SharedArray<float> a(queue, fractional_matrix(c.layout));
                const std::vector<float> rhs =
                    small_integers<float>(static_cast<std::size_t>(K_ORDER * K_VECTORS), 19);
                SharedArray<float> b(queue, rhs);
                solve_block<Policy>(c, a.get(), b.get());
                return b.values();
            }
        } // namespace

        /** @brief Names a row after its triangle, its block and its layout. */
        static std::string row_name(
            const ::testing::TestParamInfo<std::tuple<bool, int64_t, bool>>& info)
        {
            return std::string(std::get<0>(info.param) ? "Upper" : "Lower") + "From" +
                   std::to_string(static_cast<std::size_t>(std::get<1>(info.param))) +
                   (std::get<2>(info.param) ? "RowMajor" : "ColumnMajor");
        }

        /// @brief Solves one block of one triangle in one layout by both launch policies.
        class Medium_StripSolveBits
            : public ::testing::TestWithParam<std::tuple<bool, int64_t, bool>>
        {

        };

        /// @brief Tests that the strip solve gives the bits the lane solve gives.
        TEST_P(Medium_StripSolveBits, GivesTheLaneSolvesBits)
        {
            StripCase c;
            c.upper = std::get<0>(GetParam());
            c.first = std::get<1>(GetParam());
            c.layout = std::get<2>(GetParam()) ? Core::Layout::RowMajor
                                               : Core::Layout::ColumnMajor;

            const std::vector<float> lanes = solved_by<SK::LaneSolve>(c);
            const std::vector<float> strips = solved_by<SK::StripSolve>(c);

            EXPECT_EQ(strips, lanes);
        }

        // A block from step 23 is 105 steps wide, so its last strip holds one row.
        INSTANTIATE_TEST_SUITE_P(, Medium_StripSolveBits,
                                 ::testing::Combine(::testing::Bool(),
                                                    ::testing::Values(int64_t{0}, int64_t{23}),
                                                    ::testing::Bool()),
                                 row_name);

        /// @brief Tests that a whole lower triangle solved by strips gives its integer solution.
        TEST(Medium_StripSolveExact, AWholeLowerTriangleGivesItsIntegerSolution)
        {
            sycl::queue& queue = TestEnvironment::queue();
            const std::vector<double> dense = unit_diagonal_matrix<double>(K_ORDER, 3);
            const std::vector<double> triangle = triangle_of(dense, K_ORDER, false, false);
            const std::vector<double> x =
                small_integers<double>(static_cast<std::size_t>(K_ORDER * K_VECTORS), 5);
            std::vector<double> b(x.size());
            for (int64_t v = 0; v < K_VECTORS; ++v)
            {
                const std::vector<double> column(
                    x.begin() + static_cast<std::ptrdiff_t>(v * K_ORDER),
                    x.begin() + static_cast<std::ptrdiff_t>((v + 1) * K_ORDER));
                const std::vector<double> product =
                    dense_matvec(triangle, K_ORDER, K_ORDER, false, 1.0, column, 0.0, column);
                std::copy(product.begin(), product.end(),
                          b.begin() + static_cast<std::ptrdiff_t>(v * K_ORDER));
            }
            const SharedArray<double> a(
                queue, in_layout(dense, K_ORDER, K_ORDER, Core::Layout::ColumnMajor));
            SharedArray<double> solved(queue, b);

            solve_block<SK::StripSolve>(StripCase{}, a.get(), solved.get());

            EXPECT_EQ(solved.values(), x);
        }
    } // namespace Test
} // namespace SushiBLAS
