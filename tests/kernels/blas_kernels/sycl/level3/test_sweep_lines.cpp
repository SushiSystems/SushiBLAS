/**************************************************************************/
/* test_sweep_lines.cpp                                                   */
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
 * @file test_sweep_lines.cpp
 * @brief Tests that SweepLines loads every term of a square of a triangle and no other element.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <string>
#include <tuple>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/sweep_lines.hpp>
#include <SushiBLAS/blas_kernels/sycl/level3/triangle_operand.hpp>
#include <SushiBLAS/blas_kernels/unit_diagonal.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace SK = Kernels::SYCL;

            /// @brief Holds the order of the tested triangles.
            constexpr int64_t K_ORDER = 45;

            /// @brief Holds the off-diagonals of the tested band.
            constexpr int64_t K_BAND = 11;

            /// @brief Holds the rows and the columns of a loaded square.
            constexpr std::int32_t K_WIDTH = 16;

            /**
             * @brief Counts the elements of every square of the triangle whose loaded term is not
             *        the element the brick reads, or not zero where the triangle has no term.
             * @param stored The storage; element i holds i + 1, so a wrong address shows.
             */
            template<typename Brick>
            [[nodiscard]] int wrong_terms(const SK::TriangleOperand<double, Brick>& triangle,
                                          const std::vector<double>& stored)
            {
                using Lines = SK::Detail::SweepLines<double, Brick>;
                const Lines lines(triangle);
                const auto step = [&](int64_t p)
                { return triangle.forward ? p : triangle.order - 1 - p; };
                int wrong = 0;
                for (int64_t row = 0; row < triangle.order; row += K_WIDTH)
                    for (int64_t column = 0; column <= row; column += K_WIDTH)
                        for (std::int32_t lane = 0; lane < K_WIDTH; ++lane)
                        {
                            const SK::Detail::SweepSquare square =
                                lines.stored({row, column, lane, 0, K_WIDTH});
                            double terms[Lines::K_LOADS] = {};
                            lines.load(terms, stored.data(), square, square.first);
                            for (std::int32_t n = 0; n < K_WIDTH; ++n)
                            {
                                const int64_t r = row + (lines.line_is_row() ? n : lane);
                                const int64_t c = column + (lines.line_is_row() ? lane : n);
                                const bool held =
                                    c < r && r < triangle.order && r - c <= triangle.reach;
                                const double expected =
                                    held ? triangle.brick.at(stored.data(), step(r), step(c))
                                         : 0.0;
                                const double loaded =
                                    n < square.first ? 0.0 : terms[n - square.first];
                                wrong += loaded == expected ? 0 : 1;
                            }
                        }
                return wrong;
            }

            /** @brief Returns the values 1, 2, 3 and on. */
            [[nodiscard]] std::vector<double> counted(int64_t count)
            {
                std::vector<double> values(static_cast<std::size_t>(count));
                for (std::size_t i = 0; i < values.size(); ++i)
                    values[i] = static_cast<double>(i + 1);
                return values;
            }
        } // namespace

        /// @brief Loads one triangle in one layout, transposed or not.
        class Small_SweepLines : public ::testing::TestWithParam<std::tuple<bool, bool, bool>>
        {
            protected:
                /** @brief Returns the layout of the storage. */
                [[nodiscard]] static Core::Layout layout()
                {
                    return layout_of(std::get<0>(GetParam()));
                }

                /** @brief Returns the stored triangle of A. */
                [[nodiscard]] static Core::Uplo uplo()
                {
                    return uplo_of(std::get<1>(GetParam()));
                }

                /** @brief Returns whether op transposes A. */
                [[nodiscard]] static Core::Transpose transpose()
                {
                    return transpose_of(std::get<2>(GetParam()));
                }

                /** @brief Returns whether op(A) is lower triangular, solved from its first row. */
                [[nodiscard]] static bool forward()
                {
                    return std::get<1>(GetParam()) == std::get<2>(GetParam());
                }
        };

        /// @brief Tests that the terms of a dense triangle are the elements below its diagonal.
        TEST_P(Small_SweepLines, ADenseTrianglesTermsAreItsElements)
        {
            const bool by_rows = (layout() == Core::Layout::RowMajor) !=
                                 (transpose() == Core::Transpose::Trans);
            const Kernels::DenseBrick brick{
                Kernels::OperandAccess{by_rows ? K_ORDER : 1, by_rows ? 1 : K_ORDER, false}};
            const SK::TriangleOperand<double, Kernels::DenseBrick> triangle{
                brick, nullptr, 0, K_ORDER, K_ORDER, forward()};

            EXPECT_EQ(wrong_terms(triangle, counted(K_ORDER * K_ORDER)), 0);
        }

        /// @brief Tests that the terms of a band are the elements its storage holds.
        TEST_P(Small_SweepLines, ABandsTermsAreTheElementsItHolds)
        {
            using Brick = Kernels::BandBrick;
            const Brick brick{Kernels::triangle_band_access(layout(), uplo(), transpose(), K_BAND,
                                                            K_BAND + 1)};
            const SK::TriangleOperand<double, Brick> triangle{brick, nullptr, 0, K_ORDER, K_BAND,
                                                              forward()};

            EXPECT_EQ(wrong_terms(triangle, counted(K_ORDER * (K_BAND + 1))), 0);
        }

        /// @brief Tests that the terms of a packed triangle are its elements.
        TEST_P(Small_SweepLines, APackedTrianglesTermsAreItsElements)
        {
            using Brick = Kernels::PackedBrick;
            const Brick brick{Kernels::packed_access(layout(), uplo(), transpose(), K_ORDER)};
            const SK::TriangleOperand<double, Brick> triangle{brick, nullptr, 0, K_ORDER, K_ORDER,
                                                              forward()};

            EXPECT_EQ(wrong_terms(triangle, counted(K_ORDER * (K_ORDER + 1) / 2)), 0);
        }

        /// @brief Tests that a unit diagonal leaves the terms below it as they are stored.
        TEST_P(Small_SweepLines, AUnitTrianglesTermsAreTheStoredElementsBelowIt)
        {
            using Brick = Kernels::UnitDiagonal<Kernels::PackedBrick>;
            const Brick brick{Kernels::PackedBrick{
                Kernels::packed_access(layout(), uplo(), transpose(), K_ORDER)}};
            const SK::TriangleOperand<double, Brick> triangle{brick, nullptr, 0, K_ORDER, K_ORDER,
                                                              forward()};

            EXPECT_EQ(wrong_terms(triangle, counted(K_ORDER * (K_ORDER + 1) / 2)), 0);
        }

        INSTANTIATE_TEST_SUITE_P(LayoutsTrianglesAndTransposes, Small_SweepLines,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool()));
    } // namespace Test
} // namespace SushiBLAS
