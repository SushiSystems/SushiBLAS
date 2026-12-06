/**************************************************************************/
/* test_level2_complex_reference.cpp                                    */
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
 * @file test_level2_complex_reference.cpp
 * @brief Tests the reference Level 2 kernels on complex elements: the Hermitian products and
 *        updates, CONJ_TRANS, and strided vectors, against dense host loops.
 * @author Mustafa Garip
 */

#include <tuple>
#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>

#include <SushiBLAS/blas_kernels/reference/level2/gbmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/gemv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/ger.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/sbmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/spmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/spr.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/spr2.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/symv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/syr.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/syr2.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/tbmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/tpmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/trmv.hpp>
#include <SushiBLAS/blas_kernels/reference/level2/trsv.hpp>

#include "complex_level2_oracle.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace ComplexOracle;

        namespace
        {
            /// @brief Holds the order of the square cases.
            constexpr int64_t K_ORDER = 6;

            /// @brief Holds the rows of the rectangular cases.
            constexpr int64_t K_ROWS = 4;

            /// @brief Holds the columns of the rectangular cases.
            constexpr int64_t K_COLUMNS = 5;

            /// @brief Holds the rows of the band cases.
            constexpr int64_t K_BAND_ROWS = 6;

            /// @brief Holds the sub-diagonals of the general band cases.
            constexpr int64_t K_LOWER = 2;

            /// @brief Holds the super-diagonals of the general band cases.
            constexpr int64_t K_UPPER = 1;

            /// @brief Holds the off-diagonals of the triangular and symmetric band cases.
            constexpr int64_t K_OFF = 2;

            /// @brief Holds the increment of x in the strided cases.
            constexpr int64_t K_INC_X = 2;

            /// @brief Holds the increment of y in the strided cases.
            constexpr int64_t K_INC_Y = 3;

            /// @brief Holds what band storage holds outside the band.
            const Complex K_POISON(999.0, 999.0);

            /// @brief Returns the zero vector of count elements.
            std::vector<Complex> zeros(std::size_t count)
            {
                return std::vector<Complex>(count, Complex(0.0, 0.0));
            }

            /// @brief Names a row after its layout.
            std::string layout_name(const ::testing::TestParamInfo<bool>& info)
            {
                return info.param ? "RowMajor" : "ColumnMajor";
            }

            /// @brief Names a row after its layout and triangle.
            std::string hermitian_name(const ::testing::TestParamInfo<std::tuple<bool, bool>>& info)
            {
                return layout_uplo_label(std::get<0>(info.param), std::get<1>(info.param));
            }

            /// @brief Names a row after its layout, triangle and diagonal.
            std::string triangle_name(
                const ::testing::TestParamInfo<std::tuple<bool, bool, bool>>& info)
            {
                return layout_uplo_label(std::get<0>(info.param), std::get<1>(info.param)) +
                       (std::get<2>(info.param) ? "Unit" : "NonUnit");
            }
        } // namespace

        /** @brief Runs the general routines once per layout. */
        class Small_ReferenceComplexGeneral : public ::testing::TestWithParam<bool>
        {
            protected:
                /** @brief Returns the layout of the row. */
                [[nodiscard]] Core::Layout layout() const { return layout_of(GetParam()); }

                /** @brief Returns the leading dimension of a rows x cols matrix in the layout. */
                [[nodiscard]] int64_t lda(int64_t rows, int64_t cols) const
                {
                    return GetParam() ? cols : rows;
                }
        };

        /** @brief Runs the Hermitian and symmetric routines once per layout and triangle. */
        class Small_ReferenceComplexHermitian
            : public ::testing::TestWithParam<std::tuple<bool, bool>>
        {
            protected:
                /** @brief Returns the layout of the row. */
                [[nodiscard]] Core::Layout layout() const
                {
                    return layout_of(std::get<0>(GetParam()));
                }

                /** @brief Returns the triangle of the row. */
                [[nodiscard]] Core::Uplo uplo() const { return uplo_of(std::get<1>(GetParam())); }

                /** @brief Returns whether the triangle of the row is the upper one. */
                [[nodiscard]] bool upper() const { return std::get<1>(GetParam()); }
        };

        /** @brief Runs the triangular routines once per layout, triangle and diagonal. */
        class Small_ReferenceComplexTriangular
            : public ::testing::TestWithParam<std::tuple<bool, bool, bool>>
        {
            protected:
                /** @brief Returns the layout of the row. */
                [[nodiscard]] Core::Layout layout() const
                {
                    return layout_of(std::get<0>(GetParam()));
                }

                /** @brief Returns the triangle of the row. */
                [[nodiscard]] Core::Uplo uplo() const { return uplo_of(std::get<1>(GetParam())); }

                /** @brief Returns the diagonal of the row. */
                [[nodiscard]] Core::Diag diag() const { return diag_of(std::get<2>(GetParam())); }

                /** @brief Returns whether the triangle of the row is the upper one. */
                [[nodiscard]] bool upper() const { return std::get<1>(GetParam()); }

                /** @brief Returns whether the diagonal of the row is the unit one. */
                [[nodiscard]] bool unit() const { return std::get<2>(GetParam()); }
        };

        /**
         * @brief Tests that GEMV under CONJ_TRANS multiplies by the conjugate transpose of A.
         *
         * Oracle: a dense product with a conjugate transpose built by a host loop.
         * Size: small, 4 x 5.
         */
        TEST_P(Small_ReferenceComplexGeneral, GemvConjTransMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ROWS * K_COLUMNS, 1);
            const std::vector<Complex> x = values_of(K_ROWS, 2);
            std::vector<Complex> y = values_of(K_COLUMNS, 3);
            const std::vector<Complex> expected = dense_matvec(
                conjugate_transpose(a, K_ROWS, K_COLUMNS), K_COLUMNS, K_ROWS, false, K_ALPHA, x,
                K_BETA, y);

            Kernels::Reference::gemv<Complex>(layout(), Core::Transpose::ConjTrans, K_ROWS,
                                              K_COLUMNS, K_ALPHA,
                                              in_layout(a, K_ROWS, K_COLUMNS, layout()).data(),
                                              lda(K_ROWS, K_COLUMNS), x.data(), 1, K_BETA,
                                              y.data(), 1);

            EXPECT_EQ(y, expected);
        }

        /**
         * @brief Tests that GBMV under CONJ_TRANS multiplies by the conjugate transpose of the band.
         *
         * Oracle: a dense product with the conjugate transpose of the band cut out by a host loop.
         * Size: small, 6 x 5 with 2 sub-diagonals and 1 super-diagonal.
         */
        TEST_P(Small_ReferenceComplexGeneral, GbmvConjTransMultipliesByTheConjugateTransposeOfTheBand)
        {
            const int64_t ld = K_LOWER + K_UPPER + 1;
            const std::vector<Complex> a = values_of(K_BAND_ROWS * K_COLUMNS, 1);
            const std::vector<Complex> x = values_of(K_BAND_ROWS, 2);
            std::vector<Complex> y = values_of(K_COLUMNS, 3);
            const std::vector<Complex> band =
                to_band(a, K_BAND_ROWS, K_COLUMNS, K_LOWER, K_UPPER, ld, layout(), K_POISON);
            const std::vector<Complex> expected = dense_matvec(
                conjugate_transpose(band_of(a, K_BAND_ROWS, K_COLUMNS, K_LOWER, K_UPPER),
                                    K_BAND_ROWS, K_COLUMNS),
                K_COLUMNS, K_BAND_ROWS, false, K_ALPHA, x, K_BETA, y);

            Kernels::Reference::gbmv<Complex>(layout(), Core::Transpose::ConjTrans, K_BAND_ROWS,
                                              K_COLUMNS, K_LOWER, K_UPPER, K_ALPHA, band.data(),
                                              ld, x.data(), 1, K_BETA, y.data(), 1);

            EXPECT_EQ(y, expected);
        }

        /**
         * @brief Tests that GEMV reads x at an increment of 2, writes y at an increment of 3 and
         *        leaves the elements between them as they were.
         *
         * Oracle: a dense product on the contiguous copies of x and y.
         * Size: small, 4 x 5.
         */
        TEST_P(Small_ReferenceComplexGeneral, GemvOnStridedVectorsLeavesTheGapsAlone)
        {
            const std::vector<Complex> a = values_of(K_ROWS * K_COLUMNS, 1);
            const std::vector<Complex> x = values_of(K_COLUMNS, 2);
            const std::vector<Complex> y = values_of(K_ROWS, 3);
            const std::vector<Complex> expected =
                dense_matvec(a, K_ROWS, K_COLUMNS, false, K_ALPHA, x, K_BETA, y);
            std::vector<Complex> spaced_y = spaced(y, K_INC_Y);

            Kernels::Reference::gemv<Complex>(layout(), Core::Transpose::NoTrans, K_ROWS,
                                              K_COLUMNS, K_ALPHA,
                                              in_layout(a, K_ROWS, K_COLUMNS, layout()).data(),
                                              lda(K_ROWS, K_COLUMNS), spaced(x, K_INC_X).data(),
                                              K_INC_X, K_BETA, spaced_y.data(), K_INC_Y);

            EXPECT_EQ(spaced_y, spaced(expected, K_INC_Y));
        }

        /**
         * @brief Tests that GERU adds alpha * x * y^T and GERC adds alpha * x * y^H, both reading
         *        x at an increment of 2 and y at an increment of 3.
         *
         * Oracle: a host loop over the contiguous copies of x and y.
         * Size: small, 4 x 5.
         */
        TEST_P(Small_ReferenceComplexGeneral, GerAndGercOnStridedVectorsAddTheOuterProduct)
        {
            const std::vector<Complex> a = values_of(K_ROWS * K_COLUMNS, 1);
            const std::vector<Complex> x = values_of(K_ROWS, 2);
            const std::vector<Complex> y = values_of(K_COLUMNS, 3);
            std::vector<Complex> unconjugated = in_layout(a, K_ROWS, K_COLUMNS, layout());
            std::vector<Complex> conjugated = unconjugated;

            Kernels::Reference::ger<Complex>(layout(), K_ROWS, K_COLUMNS, K_ALPHA,
                                             spaced(x, K_INC_X).data(), K_INC_X,
                                             spaced(y, K_INC_Y).data(), K_INC_Y,
                                             unconjugated.data(), lda(K_ROWS, K_COLUMNS));
            Kernels::Reference::ger<Complex, Kernels::Conjugated>(
                layout(), K_ROWS, K_COLUMNS, K_ALPHA, spaced(x, K_INC_X).data(), K_INC_X,
                spaced(y, K_INC_Y).data(), K_INC_Y, conjugated.data(), lda(K_ROWS, K_COLUMNS));

            EXPECT_EQ(unconjugated,
                      in_layout(general_rank_one(a, K_ROWS, K_COLUMNS, K_ALPHA, x, y, false),
                                K_ROWS, K_COLUMNS, layout()));
            EXPECT_EQ(conjugated,
                      in_layout(general_rank_one(a, K_ROWS, K_COLUMNS, K_ALPHA, x, y, true),
                                K_ROWS, K_COLUMNS, layout()));
        }

        /**
         * @brief Tests that HEMV reads one triangle, mirrors it conjugated and takes the real
         *        part of the diagonal.
         *
         * Oracle: a dense product with the Hermitian matrix a host loop builds from the triangle.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, HemvMultipliesByTheMirroredConjugatedTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> expected = dense_matvec(
                hermitian_from(a, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA, y);

            Kernels::Reference::symv<Complex, Kernels::Conjugated>(
                layout(), uplo(), K_ORDER, K_ALPHA, in_layout(a, K_ORDER, K_ORDER, layout()).data(),
                K_ORDER, x.data(), 1, K_BETA, y.data(), 1);

            EXPECT_EQ(y, expected);
        }

        /**
         * @brief Tests that HBMV reads one triangle of a band, mirrors it conjugated and takes
         *        the real part of the diagonal.
         *
         * Oracle: a dense product with the Hermitian matrix a host loop builds from the band.
         * Size: small, order 6 with 2 off-diagonals.
         */
        TEST_P(Small_ReferenceComplexHermitian, HbmvMultipliesByTheMirroredConjugatedBand)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> band = to_triangle_band(
                a, K_ORDER, uplo(), K_OFF, K_OFF + 1, layout(), K_POISON);
            const std::vector<Complex> cut =
                band_of(a, K_ORDER, K_ORDER, upper() ? 0 : K_OFF, upper() ? K_OFF : 0);
            const std::vector<Complex> expected = dense_matvec(
                hermitian_from(cut, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA,
                y);

            Kernels::Reference::sbmv<Complex, Kernels::Conjugated>(
                layout(), uplo(), K_ORDER, K_OFF, K_ALPHA, band.data(), K_OFF + 1, x.data(), 1,
                K_BETA, y.data(), 1);

            EXPECT_EQ(y, expected);
        }

        /**
         * @brief Tests that HPMV reads one packed triangle, mirrors it conjugated and takes the
         *        real part of the diagonal.
         *
         * Oracle: a dense product with the Hermitian matrix a host loop builds from the triangle.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, HpmvMultipliesByTheMirroredConjugatedPackedTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> expected = dense_matvec(
                hermitian_from(a, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA, y);

            Kernels::Reference::spmv<Complex, Kernels::Conjugated>(
                layout(), uplo(), K_ORDER, K_ALPHA, to_packed(a, K_ORDER, uplo(), layout()).data(),
                x.data(), 1, K_BETA, y.data(), 1);

            EXPECT_EQ(y, expected);
        }

        /**
         * @brief Tests that HER adds alpha * x * x^H to one triangle, leaves the diagonal real and
         *        leaves the other triangle alone, with x at an increment of 2.
         *
         * Oracle: a host loop over the triangle.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, HerOnAStridedXUpdatesOneTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> stored = in_layout(a, K_ORDER, K_ORDER, layout());

            Kernels::Reference::syr<Complex, Kernels::Conjugated, double>(
                layout(), uplo(), K_ORDER, K_REAL_ALPHA, spaced(x, K_INC_X).data(), K_INC_X,
                stored.data(), K_ORDER);

            EXPECT_EQ(stored,
                      in_layout(hermitian_rank_one(a, K_ORDER, upper(), K_REAL_ALPHA, x), K_ORDER,
                                K_ORDER, layout()));
        }

        /**
         * @brief Tests that HER2 adds alpha * x * y^H + conj(alpha) * y * x^H to one triangle,
         *        leaves the diagonal real and leaves the other triangle alone, with x at an
         *        increment of 2 and y at 3.
         *
         * Oracle: a host loop over the triangle.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, Her2OnStridedVectorsUpdatesOneTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            std::vector<Complex> stored = in_layout(a, K_ORDER, K_ORDER, layout());

            Kernels::Reference::syr2<Complex, Kernels::Conjugated>(
                layout(), uplo(), K_ORDER, K_ALPHA, spaced(x, K_INC_X).data(), K_INC_X,
                spaced(y, K_INC_Y).data(), K_INC_Y, stored.data(), K_ORDER);

            EXPECT_EQ(stored,
                      in_layout(hermitian_rank_two(a, K_ORDER, upper(), K_ALPHA, x, y), K_ORDER,
                                K_ORDER, layout()));
        }

        /**
         * @brief Tests that HPR adds alpha * x * x^H to one packed triangle and leaves the
         *        diagonal real.
         *
         * Oracle: a host loop over the triangle, packed after the update.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, HprUpdatesOnePackedTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> packed = to_packed(a, K_ORDER, uplo(), layout());

            Kernels::Reference::spr<Complex, Kernels::Conjugated, double>(
                layout(), uplo(), K_ORDER, K_REAL_ALPHA, x.data(), 1, packed.data());

            EXPECT_EQ(packed, to_packed(hermitian_rank_one(a, K_ORDER, upper(), K_REAL_ALPHA, x),
                                        K_ORDER, uplo(), layout()));
        }

        /**
         * @brief Tests that HPR2 adds alpha * x * y^H + conj(alpha) * y * x^H to one packed
         *        triangle and leaves the diagonal real.
         *
         * Oracle: a host loop over the triangle, packed after the update.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, Hpr2UpdatesOnePackedTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            std::vector<Complex> packed = to_packed(a, K_ORDER, uplo(), layout());

            Kernels::Reference::spr2<Complex, Kernels::Conjugated>(
                layout(), uplo(), K_ORDER, K_ALPHA, x.data(), 1, y.data(), 1, packed.data());

            EXPECT_EQ(packed, to_packed(hermitian_rank_two(a, K_ORDER, upper(), K_ALPHA, x, y),
                                        K_ORDER, uplo(), layout()));
        }

        /**
         * @brief Tests that HEMV reads x at an increment of 2, writes y at an increment of 3 and
         *        leaves the elements between them as they were.
         *
         * Oracle: a dense product with the Hermitian matrix on the contiguous copies of x and y.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, HemvOnStridedVectorsLeavesTheGapsAlone)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> expected = dense_matvec(
                hermitian_from(a, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA, y);
            std::vector<Complex> spaced_y = spaced(y, K_INC_Y);

            Kernels::Reference::symv<Complex, Kernels::Conjugated>(
                layout(), uplo(), K_ORDER, K_ALPHA, in_layout(a, K_ORDER, K_ORDER, layout()).data(),
                K_ORDER, spaced(x, K_INC_X).data(), K_INC_X, K_BETA, spaced_y.data(), K_INC_Y);

            EXPECT_EQ(spaced_y, spaced(expected, K_INC_Y));
        }

        /**
         * @brief Tests that SYMV, which does not conjugate, reads x at an increment of 2, writes y
         *        at an increment of 3 and leaves the elements between them as they were.
         *
         * Oracle: a dense product with the symmetric matrix on the contiguous copies of x and y.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, SymvOnStridedVectorsLeavesTheGapsAlone)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> expected = dense_matvec(
                symmetric_from(a, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA, y);
            std::vector<Complex> spaced_y = spaced(y, K_INC_Y);

            Kernels::Reference::symv<Complex>(
                layout(), uplo(), K_ORDER, K_ALPHA, in_layout(a, K_ORDER, K_ORDER, layout()).data(),
                K_ORDER, spaced(x, K_INC_X).data(), K_INC_X, K_BETA, spaced_y.data(), K_INC_Y);

            EXPECT_EQ(spaced_y, spaced(expected, K_INC_Y));
        }

        /**
         * @brief Tests that SYR adds alpha * x * x^T, without conjugating, to one triangle, with x
         *        at an increment of 2.
         *
         * Oracle: the dense triangle update of the oracle library.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, SyrOnAStridedXUpdatesOneTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> stored = in_layout(a, K_ORDER, K_ORDER, layout());

            Kernels::Reference::syr<Complex>(layout(), uplo(), K_ORDER, K_ALPHA,
                                             spaced(x, K_INC_X).data(), K_INC_X, stored.data(),
                                             K_ORDER);

            EXPECT_EQ(stored, in_layout(triangle_update(a, K_ORDER, upper(), K_ALPHA, x, x, false),
                                        K_ORDER, K_ORDER, layout()));
        }

        /**
         * @brief Tests that SYR2 adds alpha * (x * y^T + y * x^T), without conjugating, to one
         *        triangle, with x at an increment of 2 and y at 3.
         *
         * Oracle: the dense triangle update of the oracle library.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexHermitian, Syr2OnStridedVectorsUpdatesOneTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            std::vector<Complex> stored = in_layout(a, K_ORDER, K_ORDER, layout());

            Kernels::Reference::syr2<Complex>(layout(), uplo(), K_ORDER, K_ALPHA,
                                              spaced(x, K_INC_X).data(), K_INC_X,
                                              spaced(y, K_INC_Y).data(), K_INC_Y, stored.data(),
                                              K_ORDER);

            EXPECT_EQ(stored, in_layout(triangle_update(a, K_ORDER, upper(), K_ALPHA, x, y, true),
                                        K_ORDER, K_ORDER, layout()));
        }

        /**
         * @brief Tests that TRMV under CONJ_TRANS multiplies by the conjugate transpose of the
         *        triangle and never reads the other triangle.
         *
         * Oracle: a dense product with the conjugate transpose of a triangle a host loop cuts out.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexTriangular, TrmvConjTransMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> actual = x;
            const std::vector<Complex> expected = dense_matvec(
                conjugate_transpose(triangle_of(a, K_ORDER, upper(), unit()), K_ORDER, K_ORDER),
                K_ORDER, K_ORDER, false, Complex(1.0, 0.0), x, Complex(0.0, 0.0),
                zeros(K_ORDER));

            Kernels::Reference::trmv<Complex>(layout(), uplo(), Core::Transpose::ConjTrans, diag(),
                                              K_ORDER,
                                              in_layout(a, K_ORDER, K_ORDER, layout()).data(),
                                              K_ORDER, actual.data(), 1);

            EXPECT_EQ(actual, expected);
        }

        /**
         * @brief Tests that TBMV under CONJ_TRANS multiplies by the conjugate transpose of the
         *        triangle band.
         *
         * Oracle: a dense product with the conjugate transpose of a band a host loop cuts out.
         * Size: small, order 6 with 2 off-diagonals.
         */
        TEST_P(Small_ReferenceComplexTriangular, TbmvConjTransMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> actual = x;
            const std::vector<Complex> band = to_triangle_band(
                a, K_ORDER, uplo(), K_OFF, K_OFF + 1, layout(), K_POISON);
            const std::vector<Complex> cut =
                band_of(triangle_of(a, K_ORDER, upper(), unit()), K_ORDER, K_ORDER,
                        upper() ? 0 : K_OFF, upper() ? K_OFF : 0);
            const std::vector<Complex> expected = dense_matvec(
                conjugate_transpose(cut, K_ORDER, K_ORDER), K_ORDER, K_ORDER, false,
                Complex(1.0, 0.0), x, Complex(0.0, 0.0), zeros(K_ORDER));

            Kernels::Reference::tbmv<Complex>(layout(), uplo(), Core::Transpose::ConjTrans, diag(),
                                              K_ORDER, K_OFF, band.data(), K_OFF + 1,
                                              actual.data(), 1);

            EXPECT_EQ(actual, expected);
        }

        /**
         * @brief Tests that TPMV under CONJ_TRANS multiplies by the conjugate transpose of the
         *        packed triangle.
         *
         * Oracle: a dense product with the conjugate transpose of a triangle a host loop cuts out.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexTriangular, TpmvConjTransMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> actual = x;
            const std::vector<Complex> expected = dense_matvec(
                conjugate_transpose(triangle_of(a, K_ORDER, upper(), unit()), K_ORDER, K_ORDER),
                K_ORDER, K_ORDER, false, Complex(1.0, 0.0), x, Complex(0.0, 0.0),
                zeros(K_ORDER));

            Kernels::Reference::tpmv<Complex>(layout(), uplo(), Core::Transpose::ConjTrans, diag(),
                                              K_ORDER,
                                              to_packed(a, K_ORDER, uplo(), layout()).data(),
                                              actual.data(), 1);

            EXPECT_EQ(actual, expected);
        }

        /**
         * @brief Tests that TRSV under CONJ_TRANS returns the x whose product with the conjugate
         *        transpose of the triangle is b, never reading the other triangle or, for a unit
         *        diagonal, the stored diagonal.
         *
         * Oracle: the Gaussian integer x the host multiplied out to b through a dense product.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexTriangular, TrsvConjTransRecoversTheSolution)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> stored =
                with_diagonal(a, K_ORDER, unit() ? Complex(7.0, 3.0) : Complex(2.0, 0.0));
            const std::vector<Complex> effective = triangle_of(
                with_diagonal(a, K_ORDER, unit() ? Complex(1.0, 0.0) : Complex(2.0, 0.0)), K_ORDER,
                upper(), false);
            const std::vector<Complex> solution = values_of(K_ORDER, 2);
            std::vector<Complex> b = dense_matvec(
                conjugate_transpose(effective, K_ORDER, K_ORDER), K_ORDER, K_ORDER, false,
                Complex(1.0, 0.0), solution, Complex(0.0, 0.0), zeros(K_ORDER));

            Kernels::Reference::trsv<Complex>(layout(), uplo(), Core::Transpose::ConjTrans, diag(),
                                              K_ORDER,
                                              in_layout(stored, K_ORDER, K_ORDER, layout()).data(),
                                              K_ORDER, b.data(), 1);

            EXPECT_EQ(b, solution);
        }

        /**
         * @brief Tests that TRMV reads and writes x at an increment of 2 and leaves the elements
         *        between them as they were.
         *
         * Oracle: a dense product with the triangle on the contiguous copy of x.
         * Size: small, order 6.
         */
        TEST_P(Small_ReferenceComplexTriangular, TrmvOnAStridedXLeavesTheGapsAlone)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            std::vector<Complex> spaced_x = spaced(x, K_INC_X);
            const std::vector<Complex> expected = dense_matvec(
                triangle_of(a, K_ORDER, upper(), unit()), K_ORDER, K_ORDER, false,
                Complex(1.0, 0.0), x, Complex(0.0, 0.0), zeros(K_ORDER));

            Kernels::Reference::trmv<Complex>(layout(), uplo(), Core::Transpose::NoTrans, diag(),
                                              K_ORDER,
                                              in_layout(a, K_ORDER, K_ORDER, layout()).data(),
                                              K_ORDER, spaced_x.data(), K_INC_X);

            EXPECT_EQ(spaced_x, spaced(expected, K_INC_X));
        }

        INSTANTIATE_TEST_SUITE_P(Layouts, Small_ReferenceComplexGeneral,
                                 ::testing::Bool(), layout_name);
        INSTANTIATE_TEST_SUITE_P(LayoutsAndTriangles, Small_ReferenceComplexHermitian,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()),
                                 hermitian_name);
        INSTANTIATE_TEST_SUITE_P(LayoutsTrianglesAndDiagonals, Small_ReferenceComplexTriangular,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool()),
                                 triangle_name);
    } // namespace Test
} // namespace SushiBLAS
