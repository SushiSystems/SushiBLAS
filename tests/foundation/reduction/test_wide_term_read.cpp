/**************************************************************************/
/* test_wide_term_read.cpp                                                */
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
 * @file test_wide_term_read.cpp
 * @brief Tests that a wide read folds each term of a lane once and fits only aligned inputs.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/reduction/wide_term_read.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the term of an element: the element itself in double. */
            struct ElementItself
            {
                /** @brief Returns x in double. */
                [[nodiscard]] double operator()(std::size_t, float x) const noexcept
                {
                    return static_cast<double>(x);
                }
            };

            /** @brief Returns the profile of a GPU that takes 128-bit loads. */
            [[nodiscard]] Device::Profile gpu()
            {
                Device::Profile p;
                p.is_cpu = false;
                p.compute_units = 80;
                p.sub_group_size = 32;
                return p;
            }

            /** @brief Holds the eleven values 0 to 10, aligned for a wide load. */
            alignas(16) const float K_ELEVEN[12] = {0.0f, 1.0f, 2.0f, 3.0f, 4.0f, 5.0f,
                                                    6.0f, 7.0f, 8.0f, 9.0f, 10.0f, 0.0f};
        } // namespace

        TEST(Small_WideTermRead, OneLaneFoldsEveryTermOnceAcrossARaggedTail)
        {
            const auto read = Reduce::wide_term_read<float>(ElementItself{}, K_ELEVEN);

            EXPECT_EQ((read.fold_lane<Reduce::CompensatedSum, double>(Reduce::LaneWalk{0, 11, 1})),
                      55.0);
        }

        TEST(Small_WideTermRead, TwoLanesTakeAlternateLoadsAndAlternateTailElements)
        {
            const auto read = Reduce::wide_term_read<float>(ElementItself{}, K_ELEVEN);

            // Lane 0 reads 0 to 3, 8 and 10; lane 1 reads 4 to 7 and 9.
            EXPECT_EQ((read.fold_lane<Reduce::CompensatedSum, double>(Reduce::LaneWalk{0, 11, 2})),
                      24.0);
            EXPECT_EQ((read.fold_lane<Reduce::CompensatedSum, double>(Reduce::LaneWalk{1, 11, 2})),
                      31.0);
        }

        TEST(Small_WideTermRead, AnAlignedInputOnAGPUFitsAWideRead)
        {
            EXPECT_TRUE(Reduce::fits_wide_read<float>(gpu(), 11, &K_ELEVEN[0]));
        }

        TEST(Small_WideTermRead, AnInputOffItsAlignmentDoesNotFitAWideRead)
        {
            EXPECT_FALSE(Reduce::fits_wide_read<float>(gpu(), 10, &K_ELEVEN[1]));
        }
    } // namespace Test
} // namespace SushiBLAS
