/**************************************************************************/
/* test_level2_complex_sycl.cpp                                         */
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
 * @file test_level2_complex_sycl.cpp
 * @brief Tests the SYCL Level 2 kernels on complex elements: the Hermitian products and updates,
 *        CONJ_TRANS, and strided vectors, against dense host loops on the host device.
 * @author Mustafa Garip
 */

#include <tuple>
#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/core/blas_types.hpp>
#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/blas_test_oracle/blas_flags.hpp>
#include <SushiBLAS/blas_test_oracle/blas_structured.hpp>
#include <SushiBLAS/blas_test_oracle/dense_oracle.hpp>
#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>

#include <SushiBLAS/blas_kernels/sycl/level2/gemv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/ger.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/sbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/spmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/spr.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/spr2.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/symv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/syr.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/syr2.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tbmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/tpmv.hpp>
#include <SushiBLAS/blas_kernels/sycl/level2/trmv.hpp>

#include "complex_level2_oracle.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace ComplexOracle;

        namespace
        {
            /// @brief Holds the order of the square cases; odd, so no launch shape divides it.
            constexpr int64_t K_ORDER = 13;

            /// @brief Holds the rows of the rectangular cases.
            constexpr int64_t K_ROWS = 9;

            /// @brief Holds the columns of the rectangular cases.
            constexpr int64_t K_COLUMNS = 11;

            /// @brief Holds the off-diagonals of the band cases.
            constexpr int64_t K_OFF = 3;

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

        /** @brief Runs the general routines on the host CPU queue, once per layout. */
        class Medium_SYCLComplexGeneral : public HostDeviceTest,
                                          public ::testing::WithParamInterface<bool>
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

        /** @brief Runs the Hermitian and symmetric routines on the host CPU queue, once per
         *         layout and triangle. */
        class Medium_SYCLComplexHermitian
            : public HostDeviceTest,
              public ::testing::WithParamInterface<std::tuple<bool, bool>>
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

        /** @brief Runs the triangular routines on the host CPU queue, once per layout, triangle
         *         and diagonal. */
        class Medium_SYCLComplexTriangular
            : public HostDeviceTest,
              public ::testing::WithParamInterface<std::tuple<bool, bool, bool>>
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

                /** @brief Returns the dense op(A) = A^H product of the triangle the row reads. */
                [[nodiscard]] std::vector<Complex> conjugate_product(
                    const std::vector<Complex>& dense, const std::vector<Complex>& x) const
                {
                    return dense_matvec(
                        conjugate_transpose(triangle_of(dense, K_ORDER, upper(), unit()), K_ORDER,
                                            K_ORDER),
                        K_ORDER, K_ORDER, false, Complex(1.0, 0.0), x, Complex(0.0, 0.0),
                        zeros(K_ORDER));
                }
        };

        /**
         * @brief Tests that the SYCL GEMV under CONJ_TRANS multiplies by the conjugate transpose
         *        of A, reading x at an increment of 2 and writing y at an increment of 3.
         *
         * Oracle: a dense product with a conjugate transpose built by a host loop.
         * Size: medium, 9 x 11.
         */
        TEST_P(Medium_SYCLComplexGeneral, GemvConjTransOnStridedVectorsMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ROWS * K_COLUMNS, 1);
            const std::vector<Complex> x = values_of(K_ROWS, 2);
            const std::vector<Complex> y = values_of(K_COLUMNS, 3);
            const std::vector<Complex> expected = dense_matvec(
                conjugate_transpose(a, K_ROWS, K_COLUMNS), K_COLUMNS, K_ROWS, false, K_ALPHA, x,
                K_BETA, y);
            const SharedArray<Complex> device_a(queue(), in_layout(a, K_ROWS, K_COLUMNS, layout()));
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            SharedArray<Complex> device_y(queue(), spaced(y, K_INC_Y));

            Kernels::SYCL::gemv<Complex>(queue(), layout(), Core::Transpose::ConjTrans, K_ROWS,
                                         K_COLUMNS, K_ALPHA, device_a.get(),
                                         lda(K_ROWS, K_COLUMNS), device_x.get(), K_INC_X, K_BETA,
                                         device_y.get(), K_INC_Y, {}).wait();

            EXPECT_EQ(device_y.values(), spaced(expected, K_INC_Y));
        }

        /**
         * @brief Tests that the SYCL GERU adds alpha * x * y^T and GERC adds alpha * x * y^H, both
         *        reading x at an increment of 2 and y at an increment of 3.
         *
         * Oracle: a host loop over the contiguous copies of x and y.
         * Size: medium, 9 x 11.
         */
        TEST_P(Medium_SYCLComplexGeneral, GerAndGercOnStridedVectorsAddTheOuterProduct)
        {
            const std::vector<Complex> a = values_of(K_ROWS * K_COLUMNS, 1);
            const std::vector<Complex> x = values_of(K_ROWS, 2);
            const std::vector<Complex> y = values_of(K_COLUMNS, 3);
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            const SharedArray<Complex> device_y(queue(), spaced(y, K_INC_Y));
            SharedArray<Complex> unconjugated(queue(), in_layout(a, K_ROWS, K_COLUMNS, layout()));
            SharedArray<Complex> conjugated(queue(), in_layout(a, K_ROWS, K_COLUMNS, layout()));

            Kernels::SYCL::ger<Complex>(queue(), layout(), K_ROWS, K_COLUMNS, K_ALPHA,
                                        device_x.get(), K_INC_X, device_y.get(), K_INC_Y,
                                        unconjugated.get(), lda(K_ROWS, K_COLUMNS), {}).wait();
            Kernels::SYCL::ger<Complex, Kernels::Conjugated>(
                queue(), layout(), K_ROWS, K_COLUMNS, K_ALPHA, device_x.get(), K_INC_X,
                device_y.get(), K_INC_Y, conjugated.get(), lda(K_ROWS, K_COLUMNS), {}).wait();

            EXPECT_EQ(unconjugated.values(),
                      in_layout(general_rank_one(a, K_ROWS, K_COLUMNS, K_ALPHA, x, y, false),
                                K_ROWS, K_COLUMNS, layout()));
            EXPECT_EQ(conjugated.values(),
                      in_layout(general_rank_one(a, K_ROWS, K_COLUMNS, K_ALPHA, x, y, true),
                                K_ROWS, K_COLUMNS, layout()));
        }

        /**
         * @brief Tests that the SYCL HEMV reads x at an increment of 2, writes y at an increment
         *        of 3, mirrors one triangle conjugated and takes the real part of the diagonal.
         *
         * Oracle: a dense product with the Hermitian matrix a host loop builds from the triangle.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, HemvOnStridedVectorsMultipliesByTheMirroredConjugatedTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> expected = dense_matvec(
                hermitian_from(a, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA, y);
            const SharedArray<Complex> device_a(queue(), in_layout(a, K_ORDER, K_ORDER, layout()));
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            SharedArray<Complex> device_y(queue(), spaced(y, K_INC_Y));

            Kernels::SYCL::symv<Complex, Kernels::Conjugated>(
                queue(), layout(), uplo(), K_ORDER, K_ALPHA, device_a.get(), K_ORDER,
                device_x.get(), K_INC_X, K_BETA, device_y.get(), K_INC_Y, {}).wait();

            EXPECT_EQ(device_y.values(), spaced(expected, K_INC_Y));
        }

        /**
         * @brief Tests that the SYCL SYMV, which does not conjugate, reads x at an increment of 2
         *        and writes y at an increment of 3.
         *
         * Oracle: a dense product with the symmetric matrix on the contiguous copies of x and y.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, SymvOnStridedVectorsMultipliesByTheMirroredTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> expected = dense_matvec(
                symmetric_from(a, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA, y);
            const SharedArray<Complex> device_a(queue(), in_layout(a, K_ORDER, K_ORDER, layout()));
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            SharedArray<Complex> device_y(queue(), spaced(y, K_INC_Y));

            Kernels::SYCL::symv<Complex>(queue(), layout(), uplo(), K_ORDER, K_ALPHA,
                                         device_a.get(), K_ORDER, device_x.get(), K_INC_X, K_BETA,
                                         device_y.get(), K_INC_Y, {}).wait();

            EXPECT_EQ(device_y.values(), spaced(expected, K_INC_Y));
        }

        /**
         * @brief Tests that the SYCL HBMV mirrors one triangle of a band conjugated and takes the
         *        real part of the diagonal.
         *
         * Oracle: a dense product with the Hermitian matrix a host loop builds from the band.
         * Size: medium, order 13 with 3 off-diagonals.
         */
        TEST_P(Medium_SYCLComplexHermitian, HbmvMultipliesByTheMirroredConjugatedBand)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> cut =
                band_of(a, K_ORDER, K_ORDER, upper() ? 0 : K_OFF, upper() ? K_OFF : 0);
            const std::vector<Complex> expected = dense_matvec(
                hermitian_from(cut, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA,
                y);
            const SharedArray<Complex> device_band(
                queue(), to_triangle_band(a, K_ORDER, uplo(), K_OFF, K_OFF + 1, layout(),
                                          K_POISON));
            const SharedArray<Complex> device_x(queue(), x);
            SharedArray<Complex> device_y(queue(), y);

            Kernels::SYCL::sbmv<Complex, Kernels::Conjugated>(
                queue(), layout(), uplo(), K_ORDER, K_OFF, K_ALPHA, device_band.get(), K_OFF + 1,
                device_x.get(), 1, K_BETA, device_y.get(), 1, {}).wait();

            EXPECT_EQ(device_y.values(), expected);
        }

        /**
         * @brief Tests that the SYCL HPMV mirrors one packed triangle conjugated and takes the
         *        real part of the diagonal.
         *
         * Oracle: a dense product with the Hermitian matrix a host loop builds from the triangle.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, HpmvMultipliesByTheMirroredConjugatedPackedTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const std::vector<Complex> expected = dense_matvec(
                hermitian_from(a, K_ORDER, upper()), K_ORDER, K_ORDER, false, K_ALPHA, x, K_BETA, y);
            const SharedArray<Complex> device_packed(queue(),
                                                     to_packed(a, K_ORDER, uplo(), layout()));
            const SharedArray<Complex> device_x(queue(), x);
            SharedArray<Complex> device_y(queue(), y);

            Kernels::SYCL::spmv<Complex, Kernels::Conjugated>(
                queue(), layout(), uplo(), K_ORDER, K_ALPHA, device_packed.get(), device_x.get(), 1,
                K_BETA, device_y.get(), 1, {}).wait();

            EXPECT_EQ(device_y.values(), expected);
        }

        /**
         * @brief Tests that the SYCL HER adds alpha * x * x^H to one triangle, leaves the diagonal
         *        real and leaves the other triangle alone, with x at an increment of 2.
         *
         * Oracle: a host loop over the triangle.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, HerOnAStridedXUpdatesOneTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            SharedArray<Complex> device_a(queue(), in_layout(a, K_ORDER, K_ORDER, layout()));

            Kernels::SYCL::syr<Complex, Kernels::Conjugated, double>(
                queue(), layout(), uplo(), K_ORDER, K_REAL_ALPHA, device_x.get(), K_INC_X,
                device_a.get(), K_ORDER, {}).wait();

            EXPECT_EQ(device_a.values(),
                      in_layout(hermitian_rank_one(a, K_ORDER, upper(), K_REAL_ALPHA, x), K_ORDER,
                                K_ORDER, layout()));
        }

        /**
         * @brief Tests that the SYCL HER2 adds alpha * x * y^H + conj(alpha) * y * x^H to one
         *        triangle and leaves the diagonal real, with x at an increment of 2 and y at 3.
         *
         * Oracle: a host loop over the triangle.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, Her2OnStridedVectorsUpdatesOneTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            const SharedArray<Complex> device_y(queue(), spaced(y, K_INC_Y));
            SharedArray<Complex> device_a(queue(), in_layout(a, K_ORDER, K_ORDER, layout()));

            Kernels::SYCL::syr2<Complex, Kernels::Conjugated>(
                queue(), layout(), uplo(), K_ORDER, K_ALPHA, device_x.get(), K_INC_X,
                device_y.get(), K_INC_Y, device_a.get(), K_ORDER, {}).wait();

            EXPECT_EQ(device_a.values(),
                      in_layout(hermitian_rank_two(a, K_ORDER, upper(), K_ALPHA, x, y), K_ORDER,
                                K_ORDER, layout()));
        }

        /**
         * @brief Tests that the SYCL HPR adds alpha * x * x^H to one packed triangle and leaves
         *        the diagonal real.
         *
         * Oracle: a host loop over the triangle, packed after the update.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, HprUpdatesOnePackedTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const SharedArray<Complex> device_x(queue(), x);
            SharedArray<Complex> device_packed(queue(), to_packed(a, K_ORDER, uplo(), layout()));

            Kernels::SYCL::spr<Complex, Kernels::Conjugated, double>(
                queue(), layout(), uplo(), K_ORDER, K_REAL_ALPHA, device_x.get(), 1,
                device_packed.get(), {}).wait();

            EXPECT_EQ(device_packed.values(),
                      to_packed(hermitian_rank_one(a, K_ORDER, upper(), K_REAL_ALPHA, x), K_ORDER,
                                uplo(), layout()));
        }

        /**
         * @brief Tests that the SYCL HPR2 adds alpha * x * y^H + conj(alpha) * y * x^H to one
         *        packed triangle and leaves the diagonal real.
         *
         * Oracle: a host loop over the triangle, packed after the update.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, Hpr2UpdatesOnePackedTriangleAndKeepsARealDiagonal)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const SharedArray<Complex> device_x(queue(), x);
            const SharedArray<Complex> device_y(queue(), y);
            SharedArray<Complex> device_packed(queue(), to_packed(a, K_ORDER, uplo(), layout()));

            Kernels::SYCL::spr2<Complex, Kernels::Conjugated>(
                queue(), layout(), uplo(), K_ORDER, K_ALPHA, device_x.get(), 1, device_y.get(), 1,
                device_packed.get(), {}).wait();

            EXPECT_EQ(device_packed.values(),
                      to_packed(hermitian_rank_two(a, K_ORDER, upper(), K_ALPHA, x, y), K_ORDER,
                                uplo(), layout()));
        }

        /**
         * @brief Tests that the SYCL SYR adds alpha * x * x^T, without conjugating, to one
         *        triangle, with x at an increment of 2.
         *
         * Oracle: the dense triangle update of the oracle library.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, SyrOnAStridedXUpdatesOneTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            SharedArray<Complex> device_a(queue(), in_layout(a, K_ORDER, K_ORDER, layout()));

            Kernels::SYCL::syr<Complex>(queue(), layout(), uplo(), K_ORDER, K_ALPHA,
                                        device_x.get(), K_INC_X, device_a.get(), K_ORDER,
                                        {}).wait();

            EXPECT_EQ(device_a.values(),
                      in_layout(triangle_update(a, K_ORDER, upper(), K_ALPHA, x, x, false),
                                K_ORDER, K_ORDER, layout()));
        }

        /**
         * @brief Tests that the SYCL SYR2 adds alpha * (x * y^T + y * x^T), without conjugating,
         *        to one triangle, with x at an increment of 2 and y at 3.
         *
         * Oracle: the dense triangle update of the oracle library.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexHermitian, Syr2OnStridedVectorsUpdatesOneTriangle)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> y = values_of(K_ORDER, 3);
            const SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            const SharedArray<Complex> device_y(queue(), spaced(y, K_INC_Y));
            SharedArray<Complex> device_a(queue(), in_layout(a, K_ORDER, K_ORDER, layout()));

            Kernels::SYCL::syr2<Complex>(queue(), layout(), uplo(), K_ORDER, K_ALPHA,
                                         device_x.get(), K_INC_X, device_y.get(), K_INC_Y,
                                         device_a.get(), K_ORDER, {}).wait();

            EXPECT_EQ(device_a.values(),
                      in_layout(triangle_update(a, K_ORDER, upper(), K_ALPHA, x, y, true),
                                K_ORDER, K_ORDER, layout()));
        }

        /**
         * @brief Tests that the SYCL TRMV under CONJ_TRANS multiplies by the conjugate transpose
         *        of the triangle, with x at an increment of 2, and leaves the gaps alone.
         *
         * Oracle: a dense product with the conjugate transpose of a triangle a host loop cuts out.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexTriangular, TrmvConjTransOnAStridedXMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const SharedArray<Complex> device_a(queue(), in_layout(a, K_ORDER, K_ORDER, layout()));
            SharedArray<Complex> device_x(queue(), spaced(x, K_INC_X));
            SharedArray<Complex> work(queue(), static_cast<std::size_t>(K_ORDER));

            Kernels::SYCL::trmv<Complex>(queue(), layout(), uplo(), Core::Transpose::ConjTrans,
                                         diag(), K_ORDER, device_a.get(), K_ORDER, device_x.get(),
                                         K_INC_X, work.get(), {}).wait();

            EXPECT_EQ(device_x.values(), spaced(conjugate_product(a, x), K_INC_X));
        }

        /**
         * @brief Tests that the SYCL TBMV under CONJ_TRANS multiplies by the conjugate transpose
         *        of the triangle band.
         *
         * Oracle: a dense product with the conjugate transpose of a band a host loop cuts out.
         * Size: medium, order 13 with 3 off-diagonals.
         */
        TEST_P(Medium_SYCLComplexTriangular, TbmvConjTransMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const std::vector<Complex> cut =
                band_of(triangle_of(a, K_ORDER, upper(), unit()), K_ORDER, K_ORDER,
                        upper() ? 0 : K_OFF, upper() ? K_OFF : 0);
            const std::vector<Complex> expected = dense_matvec(
                conjugate_transpose(cut, K_ORDER, K_ORDER), K_ORDER, K_ORDER, false,
                Complex(1.0, 0.0), x, Complex(0.0, 0.0), zeros(K_ORDER));
            const SharedArray<Complex> device_band(
                queue(), to_triangle_band(a, K_ORDER, uplo(), K_OFF, K_OFF + 1, layout(),
                                          K_POISON));
            SharedArray<Complex> device_x(queue(), x);
            SharedArray<Complex> work(queue(), static_cast<std::size_t>(K_ORDER));

            Kernels::SYCL::tbmv<Complex>(queue(), layout(), uplo(), Core::Transpose::ConjTrans,
                                         diag(), K_ORDER, K_OFF, device_band.get(), K_OFF + 1,
                                         device_x.get(), 1, work.get(), {}).wait();

            EXPECT_EQ(device_x.values(), expected);
        }

        /**
         * @brief Tests that the SYCL TPMV under CONJ_TRANS multiplies by the conjugate transpose
         *        of the packed triangle.
         *
         * Oracle: a dense product with the conjugate transpose of a triangle a host loop cuts out.
         * Size: medium, order 13.
         */
        TEST_P(Medium_SYCLComplexTriangular, TpmvConjTransMultipliesByTheConjugateTranspose)
        {
            const std::vector<Complex> a = values_of(K_ORDER * K_ORDER, 1);
            const std::vector<Complex> x = values_of(K_ORDER, 2);
            const SharedArray<Complex> device_packed(queue(),
                                                     to_packed(a, K_ORDER, uplo(), layout()));
            SharedArray<Complex> device_x(queue(), x);
            SharedArray<Complex> work(queue(), static_cast<std::size_t>(K_ORDER));

            Kernels::SYCL::tpmv<Complex>(queue(), layout(), uplo(), Core::Transpose::ConjTrans,
                                         diag(), K_ORDER, device_packed.get(), device_x.get(), 1,
                                         work.get(), {}).wait();

            EXPECT_EQ(device_x.values(), conjugate_product(a, x));
        }

        INSTANTIATE_TEST_SUITE_P(Layouts, Medium_SYCLComplexGeneral,
                                 ::testing::Bool(), layout_name);
        INSTANTIATE_TEST_SUITE_P(LayoutsAndTriangles, Medium_SYCLComplexHermitian,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool()),
                                 hermitian_name);
        INSTANTIATE_TEST_SUITE_P(LayoutsTrianglesAndDiagonals, Medium_SYCLComplexTriangular,
                                 ::testing::Combine(::testing::Bool(), ::testing::Bool(),
                                                    ::testing::Bool()),
                                 triangle_name);
    } // namespace Test
} // namespace SushiBLAS
