/**************************************************************************/
/* test_lu_panel_plan.cpp                                                 */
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
 * @file test_lu_panel_plan.cpp
 * @brief Tests the panel width and the local bytes of the blocked LU factor, on the host.
 * @author Mustafa Garip
 */

#include <cstddef>

#include <gtest/gtest.h>

#include <SushiBLAS/linalg_kernels/lu_panel_plan.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace Indexing = Kernels::Indexing;

        namespace
        {
            /** @brief Holds the local bytes the RTX 3080 Ti reports for one work-group. */
            constexpr std::size_t K_RTX_LOCAL_BYTES = 101376;
        } // namespace

        TEST(Small_LuPanelPlan, TheLocalBytesCountThePaddedPanelThePartialsAndThePivots)
        {
            EXPECT_EQ(Indexing::lu_panel_local_bytes(256, 32, 256, 4), std::size_t{35968});
        }

        TEST(Small_LuPanelPlan, AFloatMatrixOfOrder256TakesPanelsOf32Columns)
        {
            EXPECT_EQ(Indexing::lu_panel_width(256, 256, 4, K_RTX_LOCAL_BYTES), std::size_t{32});
        }

        TEST(Small_LuPanelPlan, APanelIsNoWiderThanTheOrder)
        {
            EXPECT_EQ(Indexing::lu_panel_width(7, 256, 8, K_RTX_LOCAL_BYTES), std::size_t{7});
        }

        TEST(Small_LuPanelPlan, APanelIsNoWiderThanTheGroup)
        {
            EXPECT_EQ(Indexing::lu_panel_width(256, 16, 4, K_RTX_LOCAL_BYTES), std::size_t{16});
        }

        TEST(Small_LuPanelPlan, APanelNarrowsUntilItFitsLocalMemory)
        {
            EXPECT_EQ(Indexing::lu_panel_width(1024, 256, 8, K_RTX_LOCAL_BYTES), std::size_t{10});
        }

        TEST(Small_LuPanelPlan, NoPanelFitsWhenOneColumnDoesNot)
        {
            EXPECT_EQ(Indexing::lu_panel_width(8192, 256, 8, K_RTX_LOCAL_BYTES), std::size_t{0});
        }

        TEST(Small_LuPanelPlan, AnEmptyMatrixTakesNoPanel)
        {
            EXPECT_EQ(Indexing::lu_panel_width(0, 256, 4, K_RTX_LOCAL_BYTES), std::size_t{0});
        }
    } // namespace Test
} // namespace SushiBLAS
