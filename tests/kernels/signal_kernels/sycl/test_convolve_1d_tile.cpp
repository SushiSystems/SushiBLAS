/**************************************************************************/
/* test_convolve_1d_tile.cpp                                              */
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
 * @file test_convolve_1d_tile.cpp
 * @brief Tests that the convolution tile gives the per-sample kernel's bits.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>

#include <SushiBLAS/host_device/host_device_test.hpp>
#include <SushiBLAS/host_device/shared_array.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/signal_kernels/sycl/convolve_1d.hpp>
#include <SushiBLAS/signal_kernels/sycl/convolve_1d_tile.hpp>

#include "support/seeded_values.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds a convolution's shape and the work-group its tiles take. */
            struct TileShape
            {
                const char* name;     /**< The row's suffix. */
                std::int64_t rows;    /**< The signal rows. */
                std::int64_t length;  /**< The samples of a row. */
                std::int64_t taps;    /**< The taps. */
                std::size_t group;    /**< The work-items of a tile. */
            };

            /** @brief Returns many tiles, one tap, taps as long as a row and a row under a tile. */
            std::vector<TileShape> tile_shapes()
            {
                return {{"ManyTilesAndAShortLastOne", 3, 2100, 63, 32},
                        {"OneTap", 2, 50, 1, 16},
                        {"TapsAsLongAsTheRow", 2, 40, 40, 16},
                        {"ARowShorterThanATile", 4, 9, 3, 64}};
            }

            /// @brief Names a row, which gtest takes as the test's suffix.
            std::string tile_shape_name(const ::testing::TestParamInfo<TileShape>& info)
            {
                return info.param.name;
            }

            /** @brief Expects the tiled kernel on @p queue to give the per-sample kernel's bits. */
            void expect_tile_gives_sample_bits(sycl::queue& queue, const TileShape& shape)
            {
                const auto outputs =
                    static_cast<std::size_t>(shape.rows * (shape.length - shape.taps + 1));
                const auto samples = static_cast<std::size_t>(shape.rows * shape.length);
                const auto tap_count = static_cast<std::size_t>(shape.taps);
                const SharedArray<float> signal(queue, seeded_values<float>(samples, 5));
                const SharedArray<float> taps(queue, seeded_values<float>(tap_count, 6));
                SharedArray<float> expected(queue, outputs);
                SharedArray<float> out(queue, outputs);

                Kernels::SYCL::convolve_1d_samples(queue, shape.rows, shape.length, shape.taps,
                                                   signal.get(), taps.get(), expected.get(), {})
                    .wait();
                Kernels::SYCL::convolve_1d_tiled(queue, shape.rows, shape.length, shape.taps,
                                                 signal.get(), taps.get(), out.get(), shape.group,
                                                 {})
                    .wait();

                EXPECT_EQ(out.values(), expected.values());
            }
        } // namespace

        /** @brief Runs both kernels on the host CPU queue, one shape at a time. */
        class Medium_SYCLConvolve1DTile : public HostDeviceTest,
                                          public ::testing::WithParamInterface<TileShape>
        {

        };

        TEST_P(Medium_SYCLConvolve1DTile, GivesThePerSampleKernelsBits)
        {
            expect_tile_gives_sample_bits(queue(), GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(, Medium_SYCLConvolve1DTile, ::testing::ValuesIn(tile_shapes()),
                                 tile_shape_name);

        /** @brief Runs both kernels on the test device, one shape at a time. */
        class Large_SYCLConvolve1DTile : public ::testing::TestWithParam<TileShape>
        {

        };

        TEST_P(Large_SYCLConvolve1DTile, GivesThePerSampleKernelsBits)
        {
            expect_tile_gives_sample_bits(TestEnvironment::queue(), GetParam());
        }

        INSTANTIATE_TEST_SUITE_P(, Large_SYCLConvolve1DTile, ::testing::ValuesIn(tile_shapes()),
                                 tile_shape_name);
    } // namespace Test
} // namespace SushiBLAS
