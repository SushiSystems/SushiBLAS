/**************************************************************************/
/* test_philox_counter.cpp                                                */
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
 * @file test_philox_counter.cpp
 * @brief Tests that PhiloxCounter maps its seed, stream and block index to the words of Philox4x32-10 and reports its seed and stream.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>
#include <limits>

#include <gtest/gtest.h>

#include <SushiBLAS/random_kernels/sycl/philox.hpp>
#include <SushiBLAS/random_kernels/sycl/philox_counter.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            namespace Random = Kernels::SYCL::Random;

            using Block = std::array<uint32_t, 4>;

            /// @brief The largest 64-bit value: every word of the counter and the key is all ones.
            constexpr uint64_t K_ALL_ONES = std::numeric_limits<uint64_t>::max();
        } // namespace

        TEST(Small_PhiloxCounter, AZeroSeedStreamAndBlockGiveTheKnownAnswerOfTheZeroCounter)
        {
            // The Random123 known answer of key (0, 0) and counter (0, 0, 0, 0).
            EXPECT_EQ(Random::PhiloxCounter(0, 0).block(0),
                      (Block{0x6627E8D5u, 0xE169C58Du, 0xBC57AC4Cu, 0x9B00DBD8u}));
        }

        TEST(Small_PhiloxCounter, AnAllOnesSeedStreamAndBlockGiveTheKnownAnswerOfTheAllOnesCounter)
        {
            // The Random123 known answer of key and counter of every word 0xFFFFFFFF.
            EXPECT_EQ(Random::PhiloxCounter(K_ALL_ONES, K_ALL_ONES).block(K_ALL_ONES),
                      (Block{0x408F276Du, 0x41C83B0Eu, 0xA20BC7C6u, 0x6D5451FDu}));
        }

        TEST(Small_PhiloxCounter, TheSeedFillsTheKeyAndTheStreamAndBlockFillTheCounterLowWordFirst)
        {
            // Key words (1, 2), then counter words (3, 4) from the stream and (5, 6) from the block.
            const Random::PhiloxCounter counter(0x0000000200000001ull, 0x0000000400000003ull);

            EXPECT_EQ(counter.block(0x0000000600000005ull), Random::philox4x32_10(1, 2, 3, 4, 5, 6));
        }

        TEST(Small_PhiloxCounter, TheSeedAndTheStreamAreReturnedAsGiven)
        {
            const Random::PhiloxCounter counter(0x1111222233334444ull, 0x5555666677778888ull);

            EXPECT_EQ(counter.seed(), 0x1111222233334444ull);
            EXPECT_EQ(counter.stream(), 0x5555666677778888ull);
        }
    } // namespace Test
} // namespace SushiBLAS
