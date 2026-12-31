/**************************************************************************/
/* test_convolution_product.cpp                                           */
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
 * @file test_convolution_product.cpp
 * @brief Tests that the three products of a convolution, summed by hand, are the reference
 *        convolution and its two gradients.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/spatial_kernels/convolution_product.hpp>
#include <SushiBLAS/spatial_kernels/phase_pixels.hpp>
#include <SushiBLAS/spatial_kernels/reference/convolution.hpp>
#include <SushiBLAS/spatial_kernels/stride_phase.hpp>
#include "convolution_rows.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns element (row, col) of a product, summed over k in order. */
            template<typename Product>
            float element_of(const Product& p, const std::vector<float>& a,
                             const std::vector<float>& b, int64_t row, int64_t col)
            {
                float sum = 0.0f;
                for (int64_t k = 0; k < p.k; ++k)
                    sum += p.a.at(a.data(), row, k) * p.b.at(b.data(), k, col);
                return sum;
            }

            /** @brief Returns the whole product row by row. */
            template<typename Product>
            std::vector<float> multiplied(const Product& p, const std::vector<float>& a,
                                          const std::vector<float>& b)
            {
                std::vector<float> c;
                for (int64_t row = 0; row < p.m; ++row)
                    for (int64_t col = 0; col < p.n; ++col)
                        c.push_back(element_of(p, a, b, row, col));
                return c;
            }

            /** @brief Returns the input gradient the products of every stride phase store. */
            std::vector<float> input_gradient_by_phase(const ConvolutionRow& row,
                                                       const std::vector<float>& dy,
                                                       const std::vector<float>& weights)
            {
                const Spatial::WindowSpan span = row.span();
                std::vector<float> dx(static_cast<std::size_t>(span.input_elements()), -1.0f);
                for (int64_t i = 0; i < Kernels::stride_phase_count(span.geometry); ++i)
                {
                    const Kernels::StridePhasePair phase = Kernels::stride_phase_of(span, i);
                    const Kernels::PhaseProduct p =
                        Kernels::phase_product(span, phase, row.filters);
                    const Kernels::PhasePixels pixels = Kernels::phase_pixels(span, phase);
                    for (int64_t pixel = 0; pixel < p.m; ++pixel)
                        for (int64_t c = 0; c < p.n; ++c)
                            dx[static_cast<std::size_t>(pixels.index(pixel, c))] =
                                element_of(p, dy, weights, pixel, c);
                }
                return dx;
            }
        } // namespace

        /** @brief Compares the products of one convolution with the reference. */
        class Small_ConvolutionProduct : public ::testing::TestWithParam<ConvolutionRow>
        {

        };

        TEST_P(Small_ConvolutionProduct, TheWindowsTimesTheFiltersAreTheConvolution)
        {
            const Spatial::WindowSpan span = GetParam().span();
            const std::vector<float> in = small_integers<float>(GetParam().input_elements(), 1);
            const std::vector<float> weights = small_integers<float>(GetParam().bank_elements(), 2);
            std::vector<float> out(GetParam().output_elements());
            Kernels::Reference::convolution(span, GetParam().filters, in.data(), weights.data(), {},
                                            out.data());

            EXPECT_EQ(multiplied(Kernels::forward_product(span, GetParam().filters), in, weights),
                      out);
        }

        TEST_P(Small_ConvolutionProduct, TheOutputGradientTimesTheWindowsIsTheFilterGradient)
        {
            const Spatial::WindowSpan span = GetParam().span();
            const std::vector<float> in = small_integers<float>(GetParam().input_elements(), 1);
            const std::vector<float> dy = small_integers<float>(GetParam().output_elements(), 3);
            std::vector<float> dweights(GetParam().bank_elements());
            Kernels::Reference::convolution_weights_backward(span, GetParam().filters, dy.data(),
                                                             in.data(), dweights.data());

            EXPECT_EQ(multiplied(Kernels::weights_product(span, GetParam().filters), dy, in),
                      dweights);
        }

        TEST_P(Small_ConvolutionProduct, TheProductsOfEveryPhaseFillTheInputGradient)
        {
            const Spatial::WindowSpan span = GetParam().span();
            const std::vector<float> dy = small_integers<float>(GetParam().output_elements(), 3);
            const std::vector<float> weights = small_integers<float>(GetParam().bank_elements(), 2);
            std::vector<float> dx(GetParam().input_elements());
            Kernels::Reference::convolution_backward(span, GetParam().filters, dy.data(),
                                                     weights.data(), dx.data());

            EXPECT_EQ(input_gradient_by_phase(GetParam(), dy, weights), dx);
        }

        INSTANTIATE_TEST_SUITE_P(, Small_ConvolutionProduct,
                                 ::testing::ValuesIn(K_SMALL_CONVOLUTION_ROWS),
                                 convolution_row_name);

        TEST(Small_ConvolutionProductProblem, TheProblemCarriesTheExtentsAndTheLease)
        {
            const ConvolutionRow& row = K_SMALL_CONVOLUTION_ROWS[0];
            const Kernels::ForwardProduct p = Kernels::forward_product(row.span(), row.filters);

            const Kernels::ProductProblem problem = p.problem(false);

            EXPECT_EQ(problem.m, row.span().windows());
            EXPECT_EQ(problem.n, row.filters);
            EXPECT_EQ(problem.k, row.span().patch_elements());
            EXPECT_FALSE(problem.admits_waiting_groups);
        }

        TEST(Small_ConvolutionProductProblem, TheWindowsStateRowsReadByVectorAndNoLead)
        {
            const ConvolutionRow& row = K_SMALL_CONVOLUTION_ROWS[0];
            const Kernels::OperandTraits windows =
                Kernels::forward_product(row.span(), row.filters).a_traits();

            EXPECT_TRUE(windows.vector_fetch);
            EXPECT_TRUE(windows.rows_contiguous);
            EXPECT_EQ(windows.lead, 0);
        }
    } // namespace Test
} // namespace SushiBLAS
