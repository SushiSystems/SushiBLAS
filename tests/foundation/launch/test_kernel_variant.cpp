/**************************************************************************/
/* test_kernel_variant.cpp                                                */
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
 * @file test_kernel_variant.cpp
 * @brief Tests that a kernel variant note reaches the observer that is set, and only that one.
 * @author Mustafa Garip
 * @see tests/foundation/launch/README.md
 */

#include <gtest/gtest.h>

#include <SushiBLAS/launch/kernel_variant.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief The last variant the test observer saw.
            Device::KernelVariant g_seen = Device::KernelVariant::GemmNoLocal;

            /// @brief How many notes the test observer saw.
            int g_count = 0;

            /// @brief Records the note it is handed.
            void remember(Device::KernelVariant variant) noexcept
            {
                g_seen = variant;
                ++g_count;
            }

            /// @brief Removes the observer when a test ends.
            class Small_KernelVariant : public ::testing::Test
            {
                protected:
                    void SetUp() override
                    {
                        g_count = 0;
                        g_seen = Device::KernelVariant::GemmNoLocal;
                    }

                    void TearDown() override
                    {
                        Device::set_kernel_variant_observer(nullptr);
                    }
            };
        } // namespace

        TEST_F(Small_KernelVariant, ANoteWithNoObserverDoesNothing)
        {
            Device::set_kernel_variant_observer(nullptr);
            Device::note_kernel_variant(Device::KernelVariant::GemmPacked);

            EXPECT_EQ(g_count, 0);
        }

        TEST_F(Small_KernelVariant, ANoteReachesTheObserverWithItsVariant)
        {
            Device::set_kernel_variant_observer(&remember);
            Device::note_kernel_variant(Device::KernelVariant::GemmDepthSplit);

            EXPECT_EQ(g_count, 1);
            EXPECT_EQ(g_seen, Device::KernelVariant::GemmDepthSplit);
        }

        TEST_F(Small_KernelVariant, ARemovedObserverStopsReceivingNotes)
        {
            Device::set_kernel_variant_observer(&remember);
            Device::set_kernel_variant_observer(nullptr);
            Device::note_kernel_variant(Device::KernelVariant::GemmLocalTiled);

            EXPECT_EQ(g_count, 0);
        }

        TEST(Small_KernelVariantName, AVariantIsNamedByItsEnumerator)
        {
            EXPECT_STREQ(Device::to_string(Device::KernelVariant::GemmLocalTiled),
                         "GemmLocalTiled");
            EXPECT_STREQ(Device::to_string(Device::K_LAST_KERNEL_VARIANT), "GemmStreamK");
        }

        TEST(Small_KernelVariantName, TheJointMatrixVariantAloneUsesTheMatrixUnits)
        {
            EXPECT_TRUE(Device::uses_matrix_unit(Device::KernelVariant::GemmJointMatrix));
            EXPECT_FALSE(Device::uses_matrix_unit(Device::KernelVariant::GemmLocalTiled));
            EXPECT_FALSE(Device::uses_matrix_unit(Device::KernelVariant::GemmDepthSliced));
        }
    } // namespace Test
} // namespace SushiBLAS
