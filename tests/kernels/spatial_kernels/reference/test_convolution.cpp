/**************************************************************************/
/* test_convolution.cpp                                                   */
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
 * @file test_convolution.cpp
 * @brief Tests the reference convolution against hand values and its two gradients as its adjoints.
 * @author Mustafa Garip
 */

#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/spatial_kernels/convolution_finish.hpp>
#include <SushiBLAS/spatial_kernels/reference/convolution.hpp>
#include "../convolution_rows.hpp"
#include "../nhwc_span.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the 1 x 2 window over a 1 x 3 image of two channels. */
            Spatial::WindowSpan hand_worked_span()
            {
                Spatial::ConvGeometry g;
                g.kernel_w = 2;
                return nhwc_span(1, 1, 3, 2, g, 0);
            }

            /// @brief The image of the hand-worked case: three pixels of two channels.
            const std::vector<float> K_IMAGE{1, 2, 3, 4, 5, 6};

            /// @brief Two filters of two taps of two channels.
            const std::vector<float> K_BANK{1, 0, 0, 1, 1, -1, 2, 1};

            /** @brief Returns the sum of the products of two vectors. */
            double paired(const std::vector<double>& a, const std::vector<double>& b)
            {
                return std::inner_product(a.begin(), a.end(), b.begin(), 0.0);
            }
        } // namespace

        TEST(Small_ReferenceConvolution, GivesTheHandWorkedSums)
        {
            std::vector<float> out(4);

            Kernels::Reference::convolution(hand_worked_span(), 2, K_IMAGE.data(), K_BANK.data(),
                                            {}, out.data());

            EXPECT_EQ(out, (std::vector<float>{1 + 4, 1 - 2 + 6 + 4, 3 + 6, 3 - 4 + 10 + 6}));
        }

        TEST(Small_ReferenceConvolution, AddsTheBiasOfEachFilterAndThenActivates)
        {
            const std::vector<float> bias{-7, 1};
            const Kernels::ConvolutionFinish finish{bias.data(),
                                                    {Spatial::ActivationKind::LeakyReLU, 0.5f}};
            std::vector<float> out(4);

            Kernels::Reference::convolution(hand_worked_span(), 2, K_IMAGE.data(), K_BANK.data(),
                                            finish, out.data());

            // The sums 5 9 9 15 become -2 10 2 16, and the negative one is halved.
            EXPECT_EQ(out, (std::vector<float>{-1, 10, 2, 16}));
        }

        /** @brief Pairs each gradient of one convolution with its forward. */
        class Small_ReferenceConvolutionAdjoint : public ::testing::TestWithParam<ConvolutionRow>
        {

        };

        TEST_P(Small_ReferenceConvolutionAdjoint, BothGradientsPairWithTheForward)
        {
            const ConvolutionRow& row = GetParam();
            const Spatial::WindowSpan span = row.span();
            const std::vector<double> x = small_integers<double>(row.input_elements(), 1);
            const std::vector<double> w = small_integers<double>(row.bank_elements(), 2);
            const std::vector<double> dy = small_integers<double>(row.output_elements(), 3);
            std::vector<double> y(row.output_elements());
            std::vector<double> dx(row.input_elements());
            std::vector<double> dw(row.bank_elements());

            Kernels::Reference::convolution(span, row.filters, x.data(), w.data(), {}, y.data());
            Kernels::Reference::convolution_backward(span, row.filters, dy.data(), w.data(),
                                                     dx.data());
            Kernels::Reference::convolution_weights_backward(span, row.filters, dy.data(),
                                                             x.data(), dw.data());

            // Every product is a small integer, so the three sums are exact.
            EXPECT_EQ(paired(y, dy), paired(x, dx));
            EXPECT_EQ(paired(y, dy), paired(w, dw));
        }

        INSTANTIATE_TEST_SUITE_P(, Small_ReferenceConvolutionAdjoint,
                                 ::testing::ValuesIn(K_SMALL_CONVOLUTION_ROWS),
                                 convolution_row_name);
    } // namespace Test
} // namespace SushiBLAS
