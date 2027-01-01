/**************************************************************************/
/* test_convolution_finish.cpp                                            */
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
 * @file test_convolution_finish.cpp
 * @brief Tests the bias and the activation a convolution applies to a sum, against hand values.
 * @author Mustafa Garip
 */

#include <array>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/spatial_kernels/convolution_finish.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            using Kernels::ConvolutionFinish;
            using Spatial::ActivationKind;
        } // namespace

        TEST(Small_ConvolutionFinish, WithoutABiasOrAnActivationTheSumIsKept)
        {
            EXPECT_EQ(ConvolutionFinish{}(-3.5f, 4, 1), -3.5f);
        }

        TEST(Small_ConvolutionFinish, TheBiasOfTheFilterIsAdded)
        {
            const std::array<float, 3> bias{10.0f, 20.0f, 30.0f};
            const ConvolutionFinish finish{bias.data(), {}};

            EXPECT_EQ(finish(1.5f, 7, 2), 31.5f);
        }

        TEST(Small_ConvolutionFinish, LeakyReLUScalesOnlyTheNegativeValuesAfterTheBias)
        {
            const std::array<float, 1> bias{1.0f};
            const ConvolutionFinish finish{bias.data(), {ActivationKind::LeakyReLU, 0.25f}};

            EXPECT_EQ(finish(-9.0f, 0, 0), -2.0f);
            EXPECT_EQ(finish(2.0f, 0, 0), 3.0f);
        }

        TEST(Small_ConvolutionFinish, SiLUIsTheValueTimesItsSigmoid)
        {
            const ConvolutionFinish finish{nullptr, {ActivationKind::SiLU, 0.0f}};

            // 2 / (1 + exp(-2)) and -2 / (1 + exp(2)), rounded from the printed decimals.
            EXPECT_FLOAT_EQ(finish(2.0f, 0, 0), 1.7615941559557649f);
            EXPECT_FLOAT_EQ(finish(-2.0f, 0, 0), -0.2384058440442351f);
            EXPECT_EQ(finish(0.0f, 0, 0), 0.0f);
        }

        TEST(Small_ConvolutionFinish, MishIsTheValueTimesTheTanhOfItsSoftplus)
        {
            const ConvolutionFinish finish{nullptr, {ActivationKind::Mish, 0.0f}};

            // x * tanh(ln(1 + exp(x))) at 2 and -2, rounded from 20 decimals.
            EXPECT_FLOAT_EQ(finish(2.0f, 0, 0), 1.9439589595339945f);
            EXPECT_FLOAT_EQ(finish(-2.0f, 0, 0), -0.25250148269570886f);
        }

        TEST(Small_ConvolutionFinish, AHalfIsRoundedOnceAfterTheBiasAndTheActivation)
        {
            const std::array<sycl::half, 1> bias{sycl::half(-1.0f)};
            const ConvolutionFinish finish{bias.data(), {ActivationKind::LeakyReLU, 3.0f}};

            // Three times -2049 is -6147, next to -6148; a sum rounded to -2048 first gives -6144.
            EXPECT_EQ(finish(sycl::half(-2048.0f), 0, 0), sycl::half(-6148.0f));
        }
    } // namespace Test
} // namespace SushiBLAS
