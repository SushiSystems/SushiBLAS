/**************************************************************************/
/* test_row_terms.cpp                                                     */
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
 * @file test_row_terms.cpp
 * @brief Tests that RowTerms gives the window of a row and each term op(A)(row, k) * x(k) of it, by coordinates and by cursor, over a dense, a band and a packed brick, on Gaussian integers and integers.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/blas_seam_kernels/band_access.hpp>
#include <SushiBLAS/blas_seam_kernels/operand_access.hpp>
#include <SushiBLAS/blas_seam_kernels/packed_access.hpp>

#include <SushiBLAS/blas_kernels/band_brick.hpp>
#include <SushiBLAS/blas_kernels/dense_brick.hpp>
#include <SushiBLAS/blas_kernels/packed_brick.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/row_terms.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Complex = std::complex<double>;

            /// @brief Returns the 3 x 3 matrix [1+i 2 3; 4 5-i 6; 7 8 9+2i] stored row by row.
            [[nodiscard]] std::vector<Complex> complex_matrix()
            {
                return {Complex(1, 1), Complex(2, 0), Complex(3, 0), Complex(4, 0), Complex(5, -1),
                        Complex(6, 0), Complex(7, 0), Complex(8, 0), Complex(9, 2)};
            }

            /// @brief Returns x = [1+i, 2, i] stored with a stride of two.
            [[nodiscard]] std::vector<Complex> strided_x()
            {
                return {Complex(1, 1), Complex(99, 99), Complex(2, 0), Complex(99, 99),
                        Complex(0, 1)};
            }

            /// @brief Returns the terms of the complex matrix, conjugated on read or not.
            [[nodiscard]] Kernels::SYCL::Detail::RowTerms<Complex, Kernels::DenseBrick, Complex>
            complex_terms(const std::vector<Complex>& a, const std::vector<Complex>& x,
                          bool conjugated)
            {
                return {Kernels::DenseBrick{Kernels::OperandAccess{3, 1, conjugated}}, a.data(),
                        x.data(), 2, 3};
            }

            /// @brief Returns the band of [1 2 3 0; 4 5 6 7; 0 8 9 10; 0 0 11 12], column by column.
            [[nodiscard]] std::vector<double> band_matrix()
            {
                return {99, 99, 1, 4, 99, 2, 5, 8, 3, 6, 9, 11, 7, 10, 12, 99};
            }
        } // namespace

        TEST(Small_RowTerms, ATermIsTheElementTimesTheElementOfXAtItsStride)
        {
            const std::vector<Complex> a = complex_matrix();
            const std::vector<Complex> x = strided_x();
            const auto terms = complex_terms(a, x, false);

            EXPECT_EQ(terms.accumulate(Complex(), 0, 0), Complex(0, 2));
            EXPECT_EQ(terms.accumulate(Complex(), 1, 1), Complex(10, -2));
            EXPECT_EQ(terms.accumulate(Complex(), 2, 2), Complex(-2, 9));
        }

        TEST(Small_RowTerms, AConjugatingBrickGivesTheTermOfTheConjugatedElement)
        {
            const std::vector<Complex> a = complex_matrix();
            const std::vector<Complex> x = strided_x();
            const auto terms = complex_terms(a, x, true);

            EXPECT_EQ(terms.accumulate(Complex(), 0, 0), Complex(2, 0));
            EXPECT_EQ(terms.accumulate(Complex(), 1, 1), Complex(10, 2));
        }

        TEST(Small_RowTerms, ATermReadByCursorIsTheTermReadByCoordinates)
        {
            const std::vector<Complex> a = complex_matrix();
            const std::vector<Complex> x = strided_x();
            const auto terms = complex_terms(a, x, false);
            auto span = terms.span(1);

            EXPECT_EQ(terms.accumulate(Complex(), 1, span.first, span.cursor), Complex(4, 4));
            terms.advance(span.cursor, 1, 0);
            EXPECT_EQ(terms.accumulate(Complex(), 1, 1, span.cursor),
                      terms.accumulate(Complex(), 1, 1));
            terms.advance(span.cursor, 1, 1);
            EXPECT_EQ(terms.accumulate(Complex(), 1, 2, span.cursor), Complex(0, 6));
        }

        TEST(Small_RowTerms, TheSpanOfADenseRowIsTheWholeRowWithACursorOnItsFirstColumn)
        {
            const std::vector<Complex> a = complex_matrix();
            const std::vector<Complex> x = strided_x();
            const auto terms = complex_terms(a, x, false);

            const auto span = terms.span(2);

            EXPECT_EQ(span.first, 0);
            EXPECT_EQ(span.count, 3);
            EXPECT_EQ(terms.accumulate(Complex(), 2, span.first, span.cursor), Complex(7, 7));
        }

        TEST(Small_RowTerms, TheWindowOfABandRowIsItsStoredBandAsFirstAndLast)
        {
            const std::vector<double> a = band_matrix();
            const std::vector<double> x = {1, 2, 3, 4};
            const Kernels::SYCL::Detail::RowTerms<double, Kernels::BandBrick, double> terms{
                Kernels::BandBrick{Kernels::band_access(Core::Layout::ColumnMajor,
                                                        Core::Transpose::NoTrans, 1, 2, 4)},
                a.data(), x.data(), 1, 4};

            EXPECT_EQ(terms.window(0).first, 0);
            EXPECT_EQ(terms.window(0).last, 3);
            EXPECT_EQ(terms.window(3).first, 2);
            EXPECT_EQ(terms.window(3).last, 4);
            EXPECT_EQ(terms.accumulate(0.0, 1, 3), 28.0);
            EXPECT_EQ(terms.accumulate(0.0, 3, 2), 33.0);
        }

        TEST(Small_RowTerms, TheWindowOfAPackedRowIsItsPartOfTheTriangle)
        {
            const std::vector<double> a = {1, 2, 5, 3, 6, 9};
            const std::vector<double> x = {1, 2, 3};
            const Kernels::SYCL::Detail::RowTerms<double, Kernels::PackedBrick, double> terms{
                Kernels::PackedBrick{Kernels::packed_access(
                    Core::Layout::ColumnMajor, Core::Uplo::Upper, Core::Transpose::NoTrans, 3)},
                a.data(), x.data(), 1, 3};

            EXPECT_EQ(terms.window(1).first, 1);
            EXPECT_EQ(terms.window(1).last, 3);
            EXPECT_EQ(terms.accumulate(0.0, 1, 2), 18.0);
        }

        TEST(Small_RowTerms, AccumulatingAddsTheTermToTheSum)
        {
            const std::vector<double> a = {3, 5};
            const std::vector<double> x = {7, 11};
            const Kernels::SYCL::Detail::RowTerms<double, Kernels::DenseBrick, double> terms{
                Kernels::DenseBrick{Kernels::OperandAccess{2, 1, false}}, a.data(), x.data(), 1, 2};

            EXPECT_EQ(terms.accumulate(100.0, 0, 1), 155.0);
        }
    } // namespace Test
} // namespace SushiBLAS
