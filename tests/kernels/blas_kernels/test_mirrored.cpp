/**************************************************************************/
/* test_mirrored.cpp                                                      */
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
 * @file test_mirrored.cpp
 * @brief Tests that Mirrored reads the whole matrix from one stored triangle over dense, band and packed storage, conjugating the mirror and keeping a real diagonal for a Hermitian matrix, and never reads the triangle that is not stored.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/mirrored.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief A value no comparison accepts, stored where the triangle that is not stored would be.
            constexpr double K_NAN = std::numeric_limits<double>::quiet_NaN();

            /// @brief A complex value no comparison accepts.
            const Complex K_COMPLEX_NAN(K_NAN, K_NAN);

            /// @brief Returns every element (r, c) of an n x n brick, read by coordinates, row by row.
            template<typename Brick, typename T>
            [[nodiscard]] std::vector<T> read_all(const Brick& brick, const std::vector<T>& p,
                                                  int64_t n)
            {
                std::vector<T> values;
                for (int64_t r = 0; r < n; ++r)
                    for (int64_t c = 0; c < n; ++c)
                        values.push_back(brick.at(p.data(), r, c));
                return values;
            }

            /// @brief Returns the elements of the window of a row, walked from its first column to its last.
            template<typename Brick, typename T>
            [[nodiscard]] std::vector<T> walk_row(const Brick& brick, const std::vector<T>& p,
                                                  int64_t row, int64_t cols)
            {
                auto span = brick.window(row, cols);
                std::vector<T> values;
                for (int64_t k = span.first; k < span.last(); ++k)
                {
                    values.push_back(brick.at(p.data(), row, k, span.cursor));
                    brick.advance(span.cursor, row, k);
                }
                return values;
            }

            /// @brief Returns the elements of the window of a row, walked from its last column to its first.
            template<typename Brick, typename T>
            [[nodiscard]] std::vector<T> walk_row_back(const Brick& brick,
                                                       const std::vector<T>& p, int64_t row,
                                                       int64_t cols)
            {
                const auto span = brick.window(row, cols);
                auto walk = brick.cursor(row, span.last() - 1);
                std::vector<T> values;
                for (int64_t k = span.last() - 1; k >= span.first; --k)
                {
                    values.push_back(brick.at(p.data(), row, k, walk));
                    brick.retreat(walk, row, k);
                }
                return values;
            }

            /// @brief Returns the symmetric matrix [1 2 3; 2 5 6; 3 6 9], row by row.
            [[nodiscard]] std::vector<double> symmetric_values()
            {
                return {1, 2, 3, 2, 5, 6, 3, 6, 9};
            }

            /// @brief Returns the Hermitian matrix [1 2+i 3-2i; 2-i 5 6+i; 3+2i 6-i 9], row by row.
            [[nodiscard]] std::vector<Complex> hermitian_values()
            {
                return {Complex(1, 0),  Complex(2, 1),  Complex(3, -2),
                        Complex(2, -1), Complex(5, 0),  Complex(6, 1),
                        Complex(3, 2),  Complex(6, -1), Complex(9, 0)};
            }

            /// @brief Names a row of a layout and a triangle.
            std::string layout_uplo_name(bool column_major, bool upper)
            {
                return std::string(column_major ? "ColumnMajor" : "RowMajor") +
                       (upper ? "Upper" : "Lower");
            }
        } // namespace

        namespace
        {
            /// @brief Holds a layout, a triangle and the dense storage of the matrix with the other triangle poisoned.
            struct DenseRow
            {
                bool column_major;
                bool upper;
                std::vector<double> storage;
            };

            /// @brief Names a dense row.
            std::string dense_row_name(const ::testing::TestParamInfo<DenseRow>& info)
            {
                return layout_uplo_name(info.param.column_major, info.param.upper);
            }

            /// @brief Returns the symmetric brick over the dense storage of a row.
            [[nodiscard]] Kernels::Mirrored<Kernels::DenseBrick, Kernels::Unconjugated>
            dense_brick_of(const DenseRow& row)
            {
                const Kernels::DenseBrick stored{Kernels::operand_access(
                    row.column_major ? Core::Layout::ColumnMajor : Core::Layout::RowMajor,
                    Core::Transpose::NoTrans, 3)};
                return Kernels::mirrored<Kernels::Unconjugated>(stored, row.upper);
            }
        } // namespace

        /// @brief Runs Mirrored over a dense matrix, one layout and one stored triangle at a time.
        class Small_MirroredDense : public ::testing::TestWithParam<DenseRow>
        {

        };

        TEST_P(Small_MirroredDense, ReadsTheWholeMatrixFromTheStoredTriangle)
        {
            const auto brick = dense_brick_of(GetParam());

            EXPECT_EQ(read_all(brick, GetParam().storage, 3), symmetric_values());
        }

        TEST_P(Small_MirroredDense, TheWindowOfARowIsTheWholeRow)
        {
            const auto brick = dense_brick_of(GetParam());

            EXPECT_EQ(brick.window(0, 3).first, 0);
            EXPECT_EQ(brick.window(0, 3).count, 3);
            EXPECT_EQ(brick.window(1, 3).first, 0);
            EXPECT_EQ(brick.window(1, 3).count, 3);
            EXPECT_EQ(brick.window(2, 3).first, 0);
            EXPECT_EQ(brick.window(2, 3).count, 3);
        }

        TEST_P(Small_MirroredDense, AWholeRowWalkCrossesTheDiagonalAndReadsTheMirrorNotTheJunk)
        {
            const auto brick = dense_brick_of(GetParam());

            EXPECT_EQ(walk_row(brick, GetParam().storage, 0, 3), (std::vector<double>{1, 2, 3}));
            EXPECT_EQ(walk_row(brick, GetParam().storage, 1, 3), (std::vector<double>{2, 5, 6}));
            EXPECT_EQ(walk_row(brick, GetParam().storage, 2, 3), (std::vector<double>{3, 6, 9}));
        }

        TEST_P(Small_MirroredDense, AWholeRowWalkBackCrossesTheDiagonalAndReadsTheMirrorNotTheJunk)
        {
            const auto brick = dense_brick_of(GetParam());

            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 0, 3),
                      (std::vector<double>{3, 2, 1}));
            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 1, 3),
                      (std::vector<double>{6, 5, 2}));
            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 2, 3),
                      (std::vector<double>{9, 6, 3}));
        }

        INSTANTIATE_TEST_SUITE_P(
            LayoutsAndTriangles, Small_MirroredDense,
            ::testing::Values(
                DenseRow{true, true, {1, K_NAN, K_NAN, 2, 5, K_NAN, 3, 6, 9}},
                DenseRow{true, false, {1, 2, 3, K_NAN, 5, 6, K_NAN, K_NAN, 9}},
                DenseRow{false, true, {1, 2, 3, K_NAN, 5, 6, K_NAN, K_NAN, 9}},
                DenseRow{false, false, {1, K_NAN, K_NAN, 2, 5, K_NAN, 3, 6, 9}}),
            dense_row_name);

        namespace
        {
            /// @brief Holds a layout, a triangle and the band storage, leading dimension 2, of [1 2 0; 2 5 6; 0 6 9] one triangle of it.
            struct BandRow
            {
                bool column_major;
                bool upper;
                std::vector<double> storage;
            };

            /// @brief Names a band row.
            std::string band_row_name(const ::testing::TestParamInfo<BandRow>& info)
            {
                return layout_uplo_name(info.param.column_major, info.param.upper);
            }

            /// @brief Returns the symmetric brick over the band storage of a row.
            [[nodiscard]] Kernels::Mirrored<Kernels::BandBrick, Kernels::Unconjugated>
            band_brick_of(const BandRow& row)
            {
                return Kernels::mirrored<Kernels::Unconjugated>(Kernels::BandBrick{
                    Kernels::triangle_band_access(
                        row.column_major ? Core::Layout::ColumnMajor : Core::Layout::RowMajor,
                        row.upper ? Core::Uplo::Upper : Core::Uplo::Lower,
                        Core::Transpose::NoTrans, 1, 2)});
            }
        } // namespace

        /// @brief Runs Mirrored over a tridiagonal band, one layout and one stored triangle at a time.
        class Small_MirroredBand : public ::testing::TestWithParam<BandRow>
        {

        };

        TEST_P(Small_MirroredBand, ReadsTheBandOfTheWholeMatrixFromTheStoredTriangle)
        {
            const auto brick = band_brick_of(GetParam());
            const std::vector<double>& p = GetParam().storage;

            EXPECT_EQ(brick.at(p.data(), 0, 0), 1.0);
            EXPECT_EQ(brick.at(p.data(), 0, 1), 2.0);
            EXPECT_EQ(brick.at(p.data(), 1, 0), 2.0);
            EXPECT_EQ(brick.at(p.data(), 1, 1), 5.0);
            EXPECT_EQ(brick.at(p.data(), 1, 2), 6.0);
            EXPECT_EQ(brick.at(p.data(), 2, 1), 6.0);
            EXPECT_EQ(brick.at(p.data(), 2, 2), 9.0);
        }

        TEST_P(Small_MirroredBand, TheWindowOfARowIsTheBandOfTheWholeMatrix)
        {
            const auto brick = band_brick_of(GetParam());

            EXPECT_EQ(brick.window(0, 3).first, 0);
            EXPECT_EQ(brick.window(0, 3).count, 2);
            EXPECT_EQ(brick.window(1, 3).first, 0);
            EXPECT_EQ(brick.window(1, 3).count, 3);
            EXPECT_EQ(brick.window(2, 3).first, 1);
            EXPECT_EQ(brick.window(2, 3).count, 2);
        }

        TEST_P(Small_MirroredBand, WalkingARowReadsItsBandAcrossTheDiagonal)
        {
            const auto brick = band_brick_of(GetParam());

            EXPECT_EQ(walk_row(brick, GetParam().storage, 0, 3), (std::vector<double>{1, 2}));
            EXPECT_EQ(walk_row(brick, GetParam().storage, 1, 3), (std::vector<double>{2, 5, 6}));
            EXPECT_EQ(walk_row(brick, GetParam().storage, 2, 3), (std::vector<double>{6, 9}));
        }

        TEST_P(Small_MirroredBand, WalkingARowBackReadsItsBandAcrossTheDiagonal)
        {
            const auto brick = band_brick_of(GetParam());

            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 0, 3),
                      (std::vector<double>{2, 1}));
            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 1, 3),
                      (std::vector<double>{6, 5, 2}));
            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 2, 3),
                      (std::vector<double>{9, 6}));
        }

        INSTANTIATE_TEST_SUITE_P(
            LayoutsAndTriangles, Small_MirroredBand,
            ::testing::Values(BandRow{true, true, {K_NAN, 1, 2, 5, 6, 9}},
                              BandRow{true, false, {1, 2, 5, 6, 9, K_NAN}},
                              BandRow{false, true, {1, 2, 5, 6, 9, K_NAN}},
                              BandRow{false, false, {K_NAN, 1, 2, 5, 6, 9}}),
            band_row_name);

        namespace
        {
            /// @brief Holds a layout, a triangle and the packed storage of [1 2 3; 2 5 6; 3 6 9] in them.
            struct PackedRow
            {
                bool column_major;
                bool upper;
                std::vector<double> storage;
            };

            /// @brief Names a packed row.
            std::string packed_row_name(const ::testing::TestParamInfo<PackedRow>& info)
            {
                return layout_uplo_name(info.param.column_major, info.param.upper);
            }

            /// @brief Returns the symmetric brick over the packed storage of a row.
            [[nodiscard]] Kernels::Mirrored<Kernels::PackedBrick, Kernels::Unconjugated>
            packed_brick_of(const PackedRow& row)
            {
                return Kernels::mirrored<Kernels::Unconjugated>(Kernels::PackedBrick{
                    Kernels::packed_access(
                        row.column_major ? Core::Layout::ColumnMajor : Core::Layout::RowMajor,
                        row.upper ? Core::Uplo::Upper : Core::Uplo::Lower,
                        Core::Transpose::NoTrans, 3)});
            }
        } // namespace

        /// @brief Runs Mirrored over a packed matrix, one layout and one stored triangle at a time.
        class Small_MirroredPacked : public ::testing::TestWithParam<PackedRow>
        {

        };

        TEST_P(Small_MirroredPacked, ReadsTheWholeMatrixFromTheStoredTriangle)
        {
            const auto brick = packed_brick_of(GetParam());

            EXPECT_EQ(read_all(brick, GetParam().storage, 3), symmetric_values());
        }

        TEST_P(Small_MirroredPacked, TheWindowOfARowIsTheWholeRow)
        {
            const auto brick = packed_brick_of(GetParam());

            EXPECT_EQ(brick.window(0, 3).first, 0);
            EXPECT_EQ(brick.window(0, 3).count, 3);
            EXPECT_EQ(brick.window(2, 3).first, 0);
            EXPECT_EQ(brick.window(2, 3).count, 3);
        }

        TEST_P(Small_MirroredPacked, WalkingARowReadsItAcrossTheDiagonal)
        {
            const auto brick = packed_brick_of(GetParam());

            EXPECT_EQ(walk_row(brick, GetParam().storage, 0, 3), (std::vector<double>{1, 2, 3}));
            EXPECT_EQ(walk_row(brick, GetParam().storage, 1, 3), (std::vector<double>{2, 5, 6}));
            EXPECT_EQ(walk_row(brick, GetParam().storage, 2, 3), (std::vector<double>{3, 6, 9}));
        }

        TEST_P(Small_MirroredPacked, WalkingARowBackReadsItAcrossTheDiagonal)
        {
            const auto brick = packed_brick_of(GetParam());

            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 0, 3),
                      (std::vector<double>{3, 2, 1}));
            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 1, 3),
                      (std::vector<double>{6, 5, 2}));
            EXPECT_EQ(walk_row_back(brick, GetParam().storage, 2, 3),
                      (std::vector<double>{9, 6, 3}));
        }

        INSTANTIATE_TEST_SUITE_P(
            LayoutsAndTriangles, Small_MirroredPacked,
            ::testing::Values(PackedRow{true, true, {1, 2, 5, 3, 6, 9}},
                              PackedRow{true, false, {1, 2, 3, 5, 6, 9}},
                              PackedRow{false, true, {1, 2, 3, 5, 6, 9}},
                              PackedRow{false, false, {1, 2, 5, 3, 6, 9}}),
            packed_row_name);

        namespace
        {
            /// @brief Returns the dense storage, row by row, of the upper triangle of a complex matrix with junk imaginary parts on the diagonal.
            [[nodiscard]] std::vector<Complex> complex_upper_storage()
            {
                return {Complex(1, 7),  Complex(2, 1),   Complex(3, -2),
                        K_COMPLEX_NAN,  Complex(5, -4),  Complex(6, 1),
                        K_COMPLEX_NAN,  K_COMPLEX_NAN,   Complex(9, 3)};
            }

            /// @brief Returns the dense storage, row by row, of the lower triangle of the Hermitian matrix with junk imaginary parts on the diagonal.
            [[nodiscard]] std::vector<Complex> complex_lower_storage()
            {
                return {Complex(1, 7),  K_COMPLEX_NAN,   K_COMPLEX_NAN,
                        Complex(2, -1), Complex(5, -4),  K_COMPLEX_NAN,
                        Complex(3, 2),  Complex(6, -1),  Complex(9, 3)};
            }

            /// @brief Returns the dense brick of the 3 x 3 matrix stored row by row, mirrored under Conj.
            template<typename Conj>
            [[nodiscard]] Kernels::Mirrored<Kernels::DenseBrick, Conj> complex_dense_brick(bool upper)
            {
                return Kernels::mirrored<Conj>(
                    Kernels::DenseBrick{Kernels::OperandAccess{3, 1, false}}, upper);
            }
        } // namespace

        TEST(Small_MirroredHermitian, TheUpperTriangleGivesTheConjugateBelowAndARealDiagonal)
        {
            const auto brick = complex_dense_brick<Kernels::Conjugated>(true);

            EXPECT_EQ(read_all(brick, complex_upper_storage(), 3), hermitian_values());
        }

        TEST(Small_MirroredHermitian, TheLowerTriangleGivesTheConjugateAboveAndARealDiagonal)
        {
            const auto brick = complex_dense_brick<Kernels::Conjugated>(false);

            EXPECT_EQ(read_all(brick, complex_lower_storage(), 3), hermitian_values());
        }

        TEST(Small_MirroredHermitian, AWalkOfAnUpperRowConjugatesTheMirrorAndKeepsTheDiagonalReal)
        {
            const auto brick = complex_dense_brick<Kernels::Conjugated>(true);
            const std::vector<Complex> p = complex_upper_storage();

            EXPECT_EQ(walk_row(brick, p, 1, 3),
                      (std::vector<Complex>{Complex(2, -1), Complex(5, 0), Complex(6, 1)}));
            EXPECT_EQ(walk_row_back(brick, p, 2, 3),
                      (std::vector<Complex>{Complex(9, 0), Complex(6, -1), Complex(3, 2)}));
        }

        TEST(Small_MirroredHermitian, AWalkOfALowerRowConjugatesTheMirrorAndKeepsTheDiagonalReal)
        {
            const auto brick = complex_dense_brick<Kernels::Conjugated>(false);
            const std::vector<Complex> p = complex_lower_storage();

            EXPECT_EQ(walk_row(brick, p, 1, 3),
                      (std::vector<Complex>{Complex(2, -1), Complex(5, 0), Complex(6, 1)}));
            EXPECT_EQ(walk_row_back(brick, p, 0, 3),
                      (std::vector<Complex>{Complex(3, -2), Complex(2, 1), Complex(1, 0)}));
        }

        TEST(Small_MirroredHermitian, APackedUpperTriangleGivesTheHermitianMatrix)
        {
            const std::vector<Complex> p = {Complex(1, 7), Complex(2, 1), Complex(5, -4),
                                            Complex(3, -2), Complex(6, 1), Complex(9, 3)};
            const auto brick = Kernels::mirrored<Kernels::Conjugated>(Kernels::PackedBrick{
                Kernels::packed_access(Core::Layout::ColumnMajor, Core::Uplo::Upper,
                                       Core::Transpose::NoTrans, 3)});

            EXPECT_EQ(read_all(brick, p, 3), hermitian_values());
            EXPECT_EQ(walk_row(brick, p, 2, 3),
                      (std::vector<Complex>{Complex(3, 2), Complex(6, -1), Complex(9, 0)}));
        }

        TEST(Small_MirroredHermitian, ABandLowerTriangleGivesTheHermitianBand)
        {
            // [1 2+i 0; 2-i 5 6+i; 0 6-i 9], the lower triangle by columns, with junk on the diagonal.
            const std::vector<Complex> p = {Complex(1, 7), Complex(2, -1), Complex(5, -4),
                                            Complex(6, -1), Complex(9, 3), K_COMPLEX_NAN};
            const auto brick = Kernels::mirrored<Kernels::Conjugated>(Kernels::BandBrick{
                Kernels::triangle_band_access(Core::Layout::ColumnMajor, Core::Uplo::Lower,
                                              Core::Transpose::NoTrans, 1, 2)});

            EXPECT_EQ(walk_row(brick, p, 0, 3),
                      (std::vector<Complex>{Complex(1, 0), Complex(2, 1)}));
            EXPECT_EQ(walk_row(brick, p, 1, 3),
                      (std::vector<Complex>{Complex(2, -1), Complex(5, 0), Complex(6, 1)}));
            EXPECT_EQ(walk_row(brick, p, 2, 3),
                      (std::vector<Complex>{Complex(6, -1), Complex(9, 0)}));
        }

        TEST(Small_MirroredSymmetric, AComplexSymmetricMatrixMirrorsWithoutConjugatingAndKeepsTheDiagonal)
        {
            const auto brick = complex_dense_brick<Kernels::Unconjugated>(true);

            EXPECT_EQ(read_all(brick, complex_upper_storage(), 3),
                      (std::vector<Complex>{Complex(1, 7), Complex(2, 1), Complex(3, -2),
                                            Complex(2, 1), Complex(5, -4), Complex(6, 1),
                                            Complex(3, -2), Complex(6, 1), Complex(9, 3)}));
        }

        TEST(Small_MirroredSymmetric, AWalkOfAComplexSymmetricRowDoesNotConjugate)
        {
            const auto brick = complex_dense_brick<Kernels::Unconjugated>(true);

            EXPECT_EQ(walk_row(brick, complex_upper_storage(), 2, 3),
                      (std::vector<Complex>{Complex(3, -2), Complex(6, 1), Complex(9, 3)}));
        }

        TEST(Small_MirroredBuilder, ATriangleBrickNamesItsOwnTriangle)
        {
            const auto upper = Kernels::mirrored<Kernels::Unconjugated>(Kernels::PackedBrick{
                Kernels::packed_access(Core::Layout::ColumnMajor, Core::Uplo::Upper,
                                       Core::Transpose::NoTrans, 3)});
            const auto lower = Kernels::mirrored<Kernels::Unconjugated>(Kernels::BandBrick{
                Kernels::triangle_band_access(Core::Layout::RowMajor, Core::Uplo::Lower,
                                              Core::Transpose::NoTrans, 1, 2)});

            EXPECT_TRUE(upper.upper);
            EXPECT_FALSE(lower.upper);
        }

        TEST(Small_MirroredBuilder, TheMirrorBrickReadsTheTransposeOfTheStoredBrick)
        {
            const std::vector<double> p = {1, 2, 5, 3, 6, 9};
            const auto brick = Kernels::mirrored<Kernels::Unconjugated>(Kernels::PackedBrick{
                Kernels::packed_access(Core::Layout::ColumnMajor, Core::Uplo::Upper,
                                       Core::Transpose::NoTrans, 3)});

            EXPECT_EQ(brick.stored.at(p.data(), 0, 2), 3.0);
            EXPECT_EQ(brick.mirror.at(p.data(), 2, 0), 3.0);
        }

        TEST(Small_MirroredBuilder, ADenseBrickIsGivenItsTriangleByTheCaller)
        {
            const auto upper = complex_dense_brick<Kernels::Unconjugated>(true);
            const auto lower = complex_dense_brick<Kernels::Unconjugated>(false);

            EXPECT_TRUE(upper.upper);
            EXPECT_FALSE(lower.upper);
        }

        TEST(Small_Mirrored, ARowIsReadFromTwoLinesSoNeitherAxisIsContiguousAndNoStrideHolds)
        {
            const auto brick = complex_dense_brick<Kernels::Unconjugated>(true);

            EXPECT_FALSE(brick.contiguous_rows());
            EXPECT_FALSE(brick.contiguous_columns());
            EXPECT_FALSE((Kernels::Mirrored<Kernels::DenseBrick, Kernels::Unconjugated>::K_STRIDED));
            EXPECT_FALSE((Kernels::Mirrored<Kernels::DenseBrick, Kernels::Unconjugated>::K_WRITABLE));
            EXPECT_TRUE((Kernels::Mirrored<Kernels::DenseBrick, Kernels::Unconjugated>::K_HAS_CURSOR));
        }

        TEST(Small_Mirrored, ConjugatedIsTheStoredBricksConjugation)
        {
            const Kernels::DenseBrick conjugating{Kernels::OperandAccess{3, 1, true}};
            const Kernels::DenseBrick plain{Kernels::OperandAccess{3, 1, false}};

            EXPECT_TRUE(Kernels::mirrored<Kernels::Unconjugated>(conjugating, true).conjugated());
            EXPECT_FALSE(Kernels::mirrored<Kernels::Unconjugated>(plain, true).conjugated());
        }

        TEST(Small_MirroredStoredTriangle, StatesTheSideTheAxisAndTheStoredWindowsOfItsTriangle)
        {
            const auto brick = Kernels::mirrored<Kernels::Unconjugated>(Kernels::PackedBrick{
                Kernels::packed_access(Core::Layout::ColumnMajor, Core::Uplo::Upper,
                                       Core::Transpose::NoTrans, 3)});

            EXPECT_TRUE(brick.stores_upper());
            EXPECT_FALSE(brick.stored_by_rows());
            EXPECT_EQ(brick.stored_row(1, 3).first, 1);
            EXPECT_EQ(brick.stored_row(1, 3).last(), 3);
            EXPECT_EQ(brick.stored_column(1, 3).first, 0);
            EXPECT_EQ(brick.stored_column(1, 3).last(), 2);
        }

        TEST(Small_MirroredStoredTriangle, ReadsAStoredElementAndDerivesItsMirrorAndDiagonal)
        {
            using Complex = std::complex<double>;
            const std::vector<double> p = {1, 2, 5, 3, 6, 9};
            const auto brick = Kernels::mirrored<Kernels::Unconjugated>(Kernels::PackedBrick{
                Kernels::packed_access(Core::Layout::ColumnMajor, Core::Uplo::Upper,
                                       Core::Transpose::NoTrans, 3)});
            using Hermitian = Kernels::Mirrored<Kernels::PackedBrick, Kernels::Conjugated>;

            EXPECT_EQ(brick.read_stored(p.data(), 0, 2), 3.0);
            EXPECT_EQ(Hermitian::mirror_element(Complex(1, 2)), Complex(1, -2));
            EXPECT_EQ(Hermitian::diagonal_element(Complex(4, 5)), Complex(4, 0));
        }
    } // namespace Test
} // namespace SushiBLAS
