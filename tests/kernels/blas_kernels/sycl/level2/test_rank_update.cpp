/**************************************************************************/
/* test_rank_update.cpp                                                   */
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
 * @file test_rank_update.cpp
 * @brief Tests that rank_update adds the term of each cell its Cells hold, one work-item per cell, and keeps or strips the diagonal's imaginary part by its policy, against hand-worked matrices.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/blas_kernels/full_cells.hpp>
#include <SushiBLAS/blas_kernels/packed_cells.hpp>
#include <SushiBLAS/blas_kernels/rank_one_term.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/rank_update.hpp>
#include <SushiBLAS/blas_kernels/triangle_cells.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief Runs rank_update over every row of the cells on the queue, adding the term into a.
            template<typename Diagonal, typename W, typename Cells, typename Term, typename T>
            void apply_update(sycl::queue& queue, const Cells& cells, const Term& term, T* a,
                              int64_t rows)
            {
                queue.submit([&](sycl::handler& h)
                {
                    Kernels::SYCL::Detail::rank_update<W, Cells, Term, Diagonal>(
                        h, cells, term, a, Kernels::SYCL::RowRange{0, rows});
                }).wait();
            }

            /// @brief Names a row after its layout and its triangle.
            std::string layout_uplo_name(bool row_major, bool upper)
            {
                return std::string(row_major ? "RowMajor" : "ColumnMajor") +
                       (upper ? "Upper" : "Lower");
            }

            /// @brief Holds a layout, a triangle and the 3 x 3 matrix of 100s after an update of that triangle.
            struct TriangleRow
            {
                bool row_major;
                bool upper;
                std::vector<double> expected;
            };

            /// @brief Names a triangle row.
            std::string triangle_row_name(const ::testing::TestParamInfo<TriangleRow>& info)
            {
                return layout_uplo_name(info.param.row_major, info.param.upper);
            }

            /// @brief Holds a layout, a triangle and the packed storage of ten after an update of the triangle.
            struct PackedRow
            {
                Core::Layout layout;
                Core::Uplo uplo;
                std::vector<double> expected;
            };

            /// @brief Names a packed row.
            std::string packed_row_name(const ::testing::TestParamInfo<PackedRow>& info)
            {
                return layout_uplo_name(info.param.layout == Core::Layout::RowMajor,
                                        info.param.uplo == Core::Uplo::Upper);
            }
        } // namespace

        /// @brief Runs rank_update over a dense triangle on the host CPU queue, one layout and triangle at a time.
        class Medium_RankUpdateTriangle : public HostDeviceTest,
                                          public ::testing::WithParamInterface<TriangleRow>
        {

        };

        TEST_P(Medium_RankUpdateTriangle, AddsTwiceXiXjToTheTriangleAndLeavesTheOtherOneAlone)
        {
            const SharedArray<double> x(queue(), std::vector<double>{1, 2, 3});
            SharedArray<double> a(queue(), std::vector<double>(9, 100.0));
            const Kernels::RankOneTerm<double, Kernels::Unconjugated> term{2.0, x.get(), 1,
                                                                           x.get(), 1};
            const Kernels::TriangleCells cells{GetParam().row_major, GetParam().upper, 3, 3};

            apply_update<Kernels::Unconjugated, double>(queue(), cells, term, a.get(), 3);

            EXPECT_EQ(a.values(), GetParam().expected);
        }

        INSTANTIATE_TEST_SUITE_P(
            LayoutsAndTriangles, Medium_RankUpdateTriangle,
            ::testing::Values(
                TriangleRow{true, true, {102, 104, 106, 100, 108, 112, 100, 100, 118}},
                TriangleRow{true, false, {102, 100, 100, 104, 108, 100, 106, 112, 118}},
                TriangleRow{false, true, {102, 100, 100, 104, 108, 100, 106, 112, 118}},
                TriangleRow{false, false, {102, 104, 106, 100, 108, 112, 100, 100, 118}}),
            triangle_row_name);

        /// @brief Runs rank_update over a full matrix on the host CPU queue, one layout at a time.
        class Medium_RankUpdateFull : public HostDeviceTest, public ::testing::WithParamInterface<bool>
        {

        };

        TEST_P(Medium_RankUpdateFull, AddsXiYjToEveryElementOfARectangularMatrix)
        {
            const SharedArray<double> x(queue(), std::vector<double>{1, 2});
            const SharedArray<double> y(queue(), std::vector<double>{3, 4, 5});
            SharedArray<double> a(queue(), std::vector<double>(6, 1.0));
            const Kernels::RankOneTerm<double, Kernels::Unconjugated> term{1.0, x.get(), 1,
                                                                           y.get(), 1};
            const Kernels::FullCells cells{GetParam(), 2, 3, GetParam() ? 3 : 2};

            apply_update<Kernels::Unconjugated, double>(queue(), cells, term, a.get(), 2);

            EXPECT_EQ(a.values(), GetParam() ? (std::vector<double>{4, 5, 6, 7, 9, 11})
                                             : (std::vector<double>{4, 7, 5, 9, 6, 11}));
        }

        INSTANTIATE_TEST_SUITE_P(Layouts, Medium_RankUpdateFull, ::testing::Bool(),
                                 [](const ::testing::TestParamInfo<bool>& info)
                                 {
                                     return info.param ? "RowMajor" : "ColumnMajor";
                                 });

        /// @brief Runs rank_update over a packed triangle on the host CPU queue, one layout and triangle at a time.
        class Medium_RankUpdatePacked : public HostDeviceTest,
                                        public ::testing::WithParamInterface<PackedRow>
        {

        };

        TEST_P(Medium_RankUpdatePacked, AddsTwiceXiXjToEveryStoredElementOfThePackedTriangle)
        {
            const SharedArray<double> x(queue(), std::vector<double>{1, 2, 3});
            SharedArray<double> a(queue(), std::vector<double>(6, 10.0));
            const Kernels::RankOneTerm<double, Kernels::Unconjugated> term{2.0, x.get(), 1,
                                                                           x.get(), 1};
            const Kernels::PackedCells cells{Kernels::packed_access(
                GetParam().layout, GetParam().uplo, Core::Transpose::NoTrans, 3)};

            apply_update<Kernels::Unconjugated, double>(queue(), cells, term, a.get(), 3);

            EXPECT_EQ(a.values(), GetParam().expected);
        }

        INSTANTIATE_TEST_SUITE_P(
            LayoutsAndTriangles, Medium_RankUpdatePacked,
            ::testing::Values(
                PackedRow{Core::Layout::ColumnMajor, Core::Uplo::Upper, {12, 14, 18, 16, 22, 28}},
                PackedRow{Core::Layout::ColumnMajor, Core::Uplo::Lower, {12, 14, 16, 18, 22, 28}},
                PackedRow{Core::Layout::RowMajor, Core::Uplo::Upper, {12, 14, 16, 18, 22, 28}},
                PackedRow{Core::Layout::RowMajor, Core::Uplo::Lower, {12, 14, 18, 16, 22, 28}}),
            packed_row_name);

        /// @brief Runs rank_update on a Hermitian rank-one term over a 2 x 2 triangle on the host CPU queue.
        class Medium_RankUpdateDiagonal : public HostDeviceTest
        {
            protected:
                /// @brief Returns [1+i 2; 9+9i 2i], row by row, whose upper triangle is updated.
                [[nodiscard]] static std::vector<Complex> prior()
                {
                    return {Complex(1, 1), Complex(2, 0), Complex(9, 9), Complex(0, 2)};
                }
        };

        TEST_F(Medium_RankUpdateDiagonal, AConjugatedDiagonalKeepsOnlyTheRealPartOfTheUpdatedElement)
        {
            // x = [1+2i, 3-i]; x_i * conj(x_j) is 5, 1+7i and 10 on the upper triangle.
            const SharedArray<Complex> x(queue(), std::vector<Complex>{Complex(1, 2), Complex(3, -1)});
            SharedArray<Complex> a(queue(), prior());
            const Kernels::RankOneTerm<Complex, Kernels::Conjugated, double> term{1.0, x.get(), 1,
                                                                                  x.get(), 1};
            const Kernels::TriangleCells cells{true, true, 2, 2};

            apply_update<Kernels::Conjugated, Complex>(queue(), cells, term, a.get(), 2);

            EXPECT_EQ(a.values(), (std::vector<Complex>{Complex(6, 0), Complex(3, 7), Complex(9, 9),
                                                        Complex(10, 0)}));
        }

        TEST_F(Medium_RankUpdateDiagonal, AnUnconjugatedDiagonalKeepsTheUpdatedElementWhole)
        {
            const SharedArray<Complex> x(queue(), std::vector<Complex>{Complex(1, 2), Complex(3, -1)});
            SharedArray<Complex> a(queue(), prior());
            const Kernels::RankOneTerm<Complex, Kernels::Conjugated, double> term{1.0, x.get(), 1,
                                                                                  x.get(), 1};
            const Kernels::TriangleCells cells{true, true, 2, 2};

            apply_update<Kernels::Unconjugated, Complex>(queue(), cells, term, a.get(), 2);

            EXPECT_EQ(a.values(), (std::vector<Complex>{Complex(6, 1), Complex(3, 7), Complex(9, 9),
                                                        Complex(10, 2)}));
        }
    } // namespace Test
} // namespace SushiBLAS
