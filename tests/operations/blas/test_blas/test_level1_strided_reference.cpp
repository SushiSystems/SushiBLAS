/**************************************************************************/
/* test_level1_strided_reference.cpp                                    */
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
 * @file test_level1_strided_reference.cpp
 * @brief Tests that every reference Level 1 kernel with an increment gives, through an increment
 *        of 2 or 3, the values it gives through the unit increment.
 * @author Mustafa Garip
 */

#include <string>
#include <vector>
#include <complex>
#include <cstddef>
#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/conjugation.hpp>
#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>

#include "level1_strided_oracle.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        using namespace Level1Oracle;

        namespace
        {
            /// @brief Holds the length of every vector.
            constexpr std::size_t K_LENGTH = 11;

            /// @brief Holds the position of the one large element the iamax case plants.
            constexpr std::size_t K_PEAK = K_LENGTH - 5;

            /// @brief Holds the element type of the complex cases.
            using Complex = std::complex<double>;

            /// @brief Returns the length as the signed count the kernels take.
            constexpr int64_t count() noexcept
            {
                return static_cast<int64_t>(K_LENGTH);
            }

            /// @brief Holds the pairs of increments the pair routines run at.
            const std::vector<Increments> K_PAIR_INCREMENTS = {{3, 3}, {3, 1}, {1, 3}};

            /// @brief Holds the increments the single-vector routines run at.
            const std::vector<int64_t> K_SINGLE_INCREMENTS = {2, 3};

            /// @brief Names a row after its pair of increments.
            std::string pair_name(const ::testing::TestParamInfo<Increments>& info)
            {
                return "X" + std::to_string(static_cast<std::size_t>(info.param.x)) + "Y" + std::to_string(static_cast<std::size_t>(info.param.y));
            }

            /// @brief Names a row after its increment.
            std::string single_name(const ::testing::TestParamInfo<int64_t>& info)
            {
                return "Increment" + std::to_string(static_cast<std::size_t>(info.param));
            }
        } // namespace

        /** @brief Runs the two-vector routines once per pair of increments. */
        class Small_ReferenceLevel1StridedPair : public ::testing::TestWithParam<Increments>
        {

        };

        /** @brief Runs the one-vector routines once per increment. */
        class Small_ReferenceLevel1StridedSingle : public ::testing::TestWithParam<int64_t>
        {

        };

        /**
         * @brief Tests that axpy through increments equals axpy through unit increments.
         *
         * Oracle: alpha * x + y by a host loop. Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedPair, AxpyThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, x, axpy_of(3.0f, x, y), GetParam(),
                             [](std::vector<float>& xb, int64_t incx, std::vector<float>& yb,
                                int64_t incy)
                             {
                                 Kernels::Reference::axpy<float>(count(), 3.0f, xb.data(), incx,
                                                                 yb.data(), incy);
                             });
        }

        /**
         * @brief Tests that copy through increments equals copy through unit increments.
         *
         * Oracle: y takes x, by construction. Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedPair, CopyThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, x, x, GetParam(),
                             [](std::vector<float>& xb, int64_t incx, std::vector<float>& yb,
                                int64_t incy)
                             {
                                 Kernels::Reference::copy<float>(count(), xb.data(), incx,
                                                                 yb.data(), incy);
                             });
        }

        /**
         * @brief Tests that swap through increments equals swap through unit increments.
         *
         * Oracle: x takes y and y takes x, by construction. Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedPair, SwapThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, y, x, GetParam(),
                             [](std::vector<float>& xb, int64_t incx, std::vector<float>& yb,
                                int64_t incy)
                             {
                                 Kernels::Reference::swap<float>(count(), xb.data(), incx,
                                                                 yb.data(), incy);
                             });
        }

        /**
         * @brief Tests that rot through increments equals rot through unit increments.
         *
         * Oracle: c * x + s * y and c * y - s * x by a host loop, with c = 2 and s = -1.
         * Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedPair, RotThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);
            const std::vector<float> y = integers_of<float>(K_LENGTH, 2);

            expect_pair_twin(x, y, rotated_x_of(2.0f, -1.0f, x, y), rotated_y_of(2.0f, -1.0f, x, y),
                             GetParam(),
                             [](std::vector<float>& xb, int64_t incx, std::vector<float>& yb,
                                int64_t incy)
                             {
                                 Kernels::Reference::rot<float>(count(), xb.data(), incx,
                                                                yb.data(), incy, 2.0f, -1.0f);
                             });
        }

        /**
         * @brief Tests that dot through increments equals dot through unit increments.
         *
         * Oracle: the sum of x_i * y_i by a host loop. Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedPair, DotThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<double> x = integers_of<double>(K_LENGTH, 4);
            const std::vector<double> y = integers_of<double>(K_LENGTH, 5);

            expect_reduction_twin<double>(
                x, y, dot_of(x, y, false), GetParam(),
                [](const std::vector<double>& xb, int64_t incx, const std::vector<double>& yb,
                   int64_t incy)
                {
                    double result = 0.0;
                    Kernels::Reference::dot<double>(count(), xb.data(), incx, yb.data(), incy,
                                                    &result);
                    return result;
                });
        }

        /**
         * @brief Tests that dotu through increments equals dotu through unit increments.
         *
         * Oracle: the sum of x_i * y_i by a host loop, on Gaussian integers. Size: small, 11
         * elements.
         */
        TEST_P(Small_ReferenceLevel1StridedPair, DotuThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<Complex> x = gaussian_of<double>(K_LENGTH, 4);
            const std::vector<Complex> y = gaussian_of<double>(K_LENGTH, 5);

            expect_reduction_twin<Complex>(
                x, y, dot_of(x, y, false), GetParam(),
                [](const std::vector<Complex>& xb, int64_t incx, const std::vector<Complex>& yb,
                   int64_t incy)
                {
                    Complex result;
                    Kernels::Reference::dot<Complex>(count(), xb.data(), incx, yb.data(), incy,
                                                     &result);
                    return result;
                });
        }

        /**
         * @brief Tests that dotc through increments equals dotc through unit increments.
         *
         * Oracle: the sum of conj(x_i) * y_i by a host loop, on Gaussian integers. Size: small,
         * 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedPair, DotcThroughIncrementsGivesTheContiguousResult)
        {
            const std::vector<Complex> x = gaussian_of<double>(K_LENGTH, 4);
            const std::vector<Complex> y = gaussian_of<double>(K_LENGTH, 5);

            expect_reduction_twin<Complex>(
                x, y, dot_of(x, y, true), GetParam(),
                [](const std::vector<Complex>& xb, int64_t incx, const std::vector<Complex>& yb,
                   int64_t incy)
                {
                    Complex result;
                    Kernels::Reference::dot<Complex, Kernels::Conjugated>(
                        count(), xb.data(), incx, yb.data(), incy, &result);
                    return result;
                });
        }

        /**
         * @brief Tests that scal through an increment equals scal through the unit increment.
         *
         * Oracle: alpha * x by a host loop, with alpha = -2. Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedSingle, ScalThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<float> x = integers_of<float>(K_LENGTH, 1);

            expect_single_twin(x, scaled_of(-2.0f, x), GetParam(),
                               [](std::vector<float>& xb, int64_t incx)
                               {
                                   Kernels::Reference::scal<float>(count(), -2.0f, xb.data(), incx);
                               });
        }

        /**
         * @brief Tests that asum through an increment equals asum through the unit increment.
         *
         * Oracle: the sum of the magnitudes by a host loop. Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedSingle, AsumThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<double> x = integers_of<double>(K_LENGTH, 4);

            expect_reduction_twin<double>(
                x, std::vector<double>{}, sum_of_magnitudes(x), Increments{GetParam(), 1},
                [](const std::vector<double>& xb, int64_t incx, const std::vector<double>&, int64_t)
                {
                    double result = 0.0;
                    Kernels::Reference::asum<double>(count(), xb.data(), incx, &result);
                    return result;
                });
        }

        /**
         * @brief Tests that nrm2 through an increment equals nrm2 through the unit increment.
         *
         * Oracle: the vector holds 2, 4 and 4 among zeros, whose norm is exactly 6.
         * Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedSingle, Nrm2ThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<double> x = norm_six_of<double>(K_LENGTH);

            expect_reduction_twin<double>(
                x, std::vector<double>{}, 6.0, Increments{GetParam(), 1},
                [](const std::vector<double>& xb, int64_t incx, const std::vector<double>&, int64_t)
                {
                    double result = 0.0;
                    Kernels::Reference::nrm2<double>(count(), xb.data(), incx, &result);
                    return result;
                });
        }

        /**
         * @brief Tests that iamax through an increment equals iamax through the unit increment.
         *
         * Oracle: the one element of magnitude 100 sits at index 6, among integers of magnitude
         * 3 or less. Size: small, 11 elements.
         */
        TEST_P(Small_ReferenceLevel1StridedSingle, IamaxThroughAnIncrementGivesTheContiguousResult)
        {
            const std::vector<double> x =
                with_peak(integers_of<double>(K_LENGTH, 4), K_PEAK, 100.0);

            expect_reduction_twin<int64_t>(
                x, std::vector<double>{}, static_cast<int64_t>(K_PEAK), Increments{GetParam(), 1},
                [](const std::vector<double>& xb, int64_t incx, const std::vector<double>&, int64_t)
                {
                    int64_t result = -1;
                    Kernels::Reference::iamax<double>(count(), xb.data(), incx, &result);
                    return result;
                });
        }

        INSTANTIATE_TEST_SUITE_P(PairsOfIncrements, Small_ReferenceLevel1StridedPair,
                                 ::testing::ValuesIn(K_PAIR_INCREMENTS), pair_name);
        INSTANTIATE_TEST_SUITE_P(Increments, Small_ReferenceLevel1StridedSingle,
                                 ::testing::ValuesIn(K_SINGLE_INCREMENTS), single_name);
    } // namespace Test
} // namespace SushiBLAS
