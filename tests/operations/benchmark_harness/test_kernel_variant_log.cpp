/**************************************************************************/
/* test_kernel_variant_log.cpp                                            */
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
 * @file test_kernel_variant_log.cpp
 * @brief Tests which kernel variants KernelVariantLog names and where it passes a note on.
 * @author Mustafa Garip
 * @see tests/operations/benchmark_harness/README.md
 */

#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/benchmark_harness/kernel_variant_log.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief How many notes the observer below the log saw.
            int g_passed_on = 0;

            /// @brief Counts the note it is handed.
            void count_note(Device::KernelVariant) noexcept
            {
                ++g_passed_on;
            }

            /** @brief Installs the log over an observer, and empties the slot when a test ends. */
            class Small_KernelVariantLog : public ::testing::Test
            {
                protected:
                    void SetUp() override
                    {
                        g_passed_on = 0;
                        Device::set_kernel_variant_observer(&count_note);
                        Bench::KernelVariantLog::install();
                        static_cast<void>(Bench::KernelVariantLog::take());
                    }

                    void TearDown() override
                    {
                        Bench::KernelVariantLog::remove();
                        Device::set_kernel_variant_observer(nullptr);
                    }
            };
        } // namespace

        TEST_F(Small_KernelVariantLog, AVariantNotedTwiceIsReturnedOnce)
        {
            Device::note_kernel_variant(Device::KernelVariant::GemmPacked);
            Device::note_kernel_variant(Device::KernelVariant::GemmStreamK);
            Device::note_kernel_variant(Device::KernelVariant::GemmPacked);

            EXPECT_EQ(Bench::KernelVariantLog::take(),
                      (std::vector<Device::KernelVariant>{Device::KernelVariant::GemmPacked,
                                                          Device::KernelVariant::GemmStreamK}));
        }

        TEST_F(Small_KernelVariantLog, TakingTheVariantsForgetsThem)
        {
            Device::note_kernel_variant(Device::KernelVariant::GemmPacked);
            static_cast<void>(Bench::KernelVariantLog::take());

            EXPECT_TRUE(Bench::KernelVariantLog::take().empty());
        }

        TEST_F(Small_KernelVariantLog, ANoteReachesTheObserverSetBeforeTheLog)
        {
            Device::note_kernel_variant(Device::KernelVariant::GemmPacked);

            EXPECT_EQ(g_passed_on, 1);
        }

        TEST_F(Small_KernelVariantLog, InstallingItTwiceStillPassesANoteOnOnce)
        {
            Bench::KernelVariantLog::install();
            Device::note_kernel_variant(Device::KernelVariant::GemmPacked);

            EXPECT_EQ(g_passed_on, 1);
        }

        TEST_F(Small_KernelVariantLog, RemovingItPutsTheEarlierObserverBack)
        {
            Bench::KernelVariantLog::remove();

            EXPECT_EQ(Device::kernel_variant_slot().load(), &count_note);
        }
    } // namespace Test
} // namespace SushiBLAS
