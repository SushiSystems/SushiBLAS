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
 * @brief Tests the SYCL convolution and its two gradients against the reference ones.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/geometry/convolution_activation.hpp>
#include <SushiBLAS/geometry/spatial_geometry.hpp>
#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/small_integers/small_integers.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_strategy.hpp>
#include <SushiBLAS/blas_seam_kernels/level3/plan_product.hpp>
#include <SushiBLAS/spatial_kernels/convolution_finish.hpp>
#include <SushiBLAS/spatial_kernels/convolution_product.hpp>
#include <SushiBLAS/spatial_kernels/reference/convolution.hpp>
#include <SushiBLAS/spatial_kernels/sycl/convolution.hpp>
#include "support/recorded_queue_test.hpp"
#include "../convolution_rows.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Runs the kernels of one convolution on the host CPU queue. */
        class Medium_SYCLConvolution : public HostDeviceTest,
                                       public ::testing::WithParamInterface<ConvolutionRow>
        {
            protected:
                /** @brief Returns the launch of a product that is given no scratch. */
                template<typename Product>
                [[nodiscard]] Kernels::SYCL::ProductLaunch launch_of(const Product& p)
                {
                    return {Kernels::plan_product<float>(
                        Device::profile_for(queue()), p.problem(false), p.a_traits(), p.b_traits(),
                        Kernels::StoreTraits{}, false, "", Kernels::GemmStrategy::automatic())};
                }

                /** @brief Returns @p count shared integers drawn with @p seed. */
                [[nodiscard]] SharedArray<float> shared_integers(std::size_t count,
                                                                 std::uint32_t seed)
                {
                    return SharedArray<float>(queue(), small_integers<float>(count, seed));
                }
        };

        TEST_P(Medium_SYCLConvolution, MatchesTheReference)
        {
            const ConvolutionRow& row = GetParam();
            const Spatial::WindowSpan span = row.span();
            const SharedArray<float> in = shared_integers(row.input_elements(), 1);
            const SharedArray<float> weights = shared_integers(row.bank_elements(), 2);
            const SharedArray<float> bias =
                shared_integers(static_cast<std::size_t>(row.filters), 4);
            const Kernels::ConvolutionFinish finish{bias.get(),
                                                    {Spatial::ActivationKind::LeakyReLU, 0.5f}};
            std::vector<float> expected(row.output_elements());
            Kernels::Reference::convolution(span, row.filters, in.get(), weights.get(), finish,
                                            expected.data());
            SharedArray<float> out(queue(), row.output_elements());

            Kernels::SYCL::convolution<float>(
                queue(), launch_of(Kernels::forward_product(span, row.filters)), span, row.filters,
                in.get(), weights.get(), finish, out.get(), {}).wait();

            EXPECT_EQ(out.values(), expected);
        }

        TEST_P(Medium_SYCLConvolution, TheFilterGradientMatchesTheReference)
        {
            const ConvolutionRow& row = GetParam();
            const Spatial::WindowSpan span = row.span();
            const SharedArray<float> in = shared_integers(row.input_elements(), 1);
            const SharedArray<float> dy = shared_integers(row.output_elements(), 3);
            std::vector<float> expected(row.bank_elements());
            Kernels::Reference::convolution_weights_backward(span, row.filters, dy.get(), in.get(),
                                                             expected.data());
            SharedArray<float> dweights(queue(), row.bank_elements());

            Kernels::SYCL::convolution_weights_backward<float>(
                queue(), launch_of(Kernels::weights_product(span, row.filters)), span, row.filters,
                dy.get(), in.get(), dweights.get(), {}).wait();

            EXPECT_EQ(dweights.values(), expected);
        }

        TEST_P(Medium_SYCLConvolution, TheInputGradientMatchesTheReference)
        {
            const ConvolutionRow& row = GetParam();
            const Spatial::WindowSpan span = row.span();
            const SharedArray<float> dy = shared_integers(row.output_elements(), 3);
            const SharedArray<float> weights = shared_integers(row.bank_elements(), 2);
            std::vector<float> expected(row.input_elements());
            Kernels::Reference::convolution_backward(span, row.filters, dy.get(), weights.get(),
                                                     expected.data());
            SharedArray<float> dx(queue(), std::vector<float>(row.input_elements(), -1.0f));

            Kernels::SYCL::convolution_backward<float>(queue(), span, row.filters, dy.get(),
                                                       weights.get(), dx.get(), {}).wait();

            EXPECT_EQ(dx.values(), expected);
        }

        /** @brief Records the input gradient of a convolution of stride two. */
        class Medium_RecordedConvolution : public RecordedQueueTest
        {

        };

        TEST_F(Medium_RecordedConvolution, TheLastPhaseOfTheInputGradientEndsTheOthers)
        {
            const ConvolutionRow row{"", 1, 4, 4, 2, 3, {3, 3, 2, 2, 1, 1, 1, 1}, 1};
            const SharedArray<float> dy(queue_, small_integers<float>(row.output_elements(), 3));
            const SharedArray<float> weights(queue_, small_integers<float>(row.bank_elements(), 2));
            SharedArray<float> dx(queue_, std::vector<float>(row.input_elements(), -1.0f));

            const Device::SubmittedEvents phases = Kernels::SYCL::convolution_backward<float>(
                queue_, row.span(), row.filters, dy.get(), weights.get(), dx.get(), {});

            // A node that no other waits for is an end; a task is told only of its last event.
            EXPECT_EQ(phases.events().size(), 4u);
            const std::optional<std::ptrdiff_t> ends = ends_of_the_recording();
            if (!ends)
                GTEST_SKIP() << "the SYCL implementation does not list the nodes of a graph";
            EXPECT_EQ(*ends, 1);
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLConvolution,
                                 ::testing::ValuesIn(K_SMALL_CONVOLUTION_ROWS),
                                 convolution_row_name);
    } // namespace Test
} // namespace SushiBLAS
