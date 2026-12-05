/**************************************************************************/
/* test_gemm_tile_fetch.cpp                                               */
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
 * @file test_gemm_tile_fetch.cpp
 * @brief Tests that each GEMM fetch calls its tile fetch once and reads 16 bytes in order.
 * @author Mustafa Garip
 */

#include <cstdint>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_tile_fetch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Records each K-step a fetch is called with. */
            class StepRecorder final
            {
                public:
                    /** @brief Returns the callable a fetch calls with the first K-step of a tile. */
                    [[nodiscard]] auto fetch()
                    {
                        return [this](std::int64_t k0)
                        {
                            ++calls_;
                            last_ = k0;
                        };
                    }

                    /** @brief Returns how many times the fetch was called. */
                    [[nodiscard]] int calls() const noexcept { return calls_; }

                    /** @brief Returns the K-step of the last call. */
                    [[nodiscard]] std::int64_t last() const noexcept { return last_; }

                private:
                    /// @brief Calls so far.
                    int calls_ = 0;

                    /// @brief The K-step of the last call.
                    std::int64_t last_ = -1;
            };
        } // namespace

        TEST(Small_GemmTileFetch, TheCalledFetchCallsTheTileFetchOnceWithItsStep)
        {
            StepRecorder recorder;

            Kernels::GemmCalledFetch::call(recorder.fetch(), 48);

            EXPECT_EQ(recorder.calls(), 1);
            EXPECT_EQ(recorder.last(), 48);
        }

        TEST(Small_GemmTileFetch, TheInlinedFetchCallsTheTileFetchOnceWithItsStep)
        {
            StepRecorder recorder;

            Kernels::GemmInlinedFetch::call(recorder.fetch(), 48);

            EXPECT_EQ(recorder.calls(), 1);
            EXPECT_EQ(recorder.last(), 48);
        }

        TEST(Small_GemmTileFetch, TheInlinedFetchCopiesFourAlignedFloatsInOrder)
        {
            alignas(16) const float source[4] = {1.5F, -2.0F, 3.25F, 4.0F};
            float out[4] = {};

            Kernels::GemmInlinedFetch::load_lanes<4>(source, out);

            EXPECT_EQ(out[0], 1.5F);
            EXPECT_EQ(out[1], -2.0F);
            EXPECT_EQ(out[2], 3.25F);
            EXPECT_EQ(out[3], 4.0F);
        }

        TEST(Small_GemmTileFetch, TheInlinedFetchCopiesTwoAlignedDoublesInOrder)
        {
            alignas(16) const double source[2] = {0.125, -7.0};
            double out[2] = {};

            Kernels::GemmInlinedFetch::load_lanes<2>(source, out);

            EXPECT_EQ(out[0], 0.125);
            EXPECT_EQ(out[1], -7.0);
        }
    } // namespace Test
} // namespace SushiBLAS
