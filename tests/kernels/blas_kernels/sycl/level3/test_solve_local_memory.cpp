/**************************************************************************/
/* test_solve_local_memory.cpp                                            */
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
 * @file test_solve_local_memory.cpp
 * @brief Tests the local bytes a group solve and a lane solve request, and the panels planned against them.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <string>
#include <tuple>

#include <gtest/gtest.h>

#include <SushiBLAS/launch/device_policy.hpp>

#include <SushiBLAS/blas_kernels/sycl/level3/solve_local_memory.hpp>

#include "solve_profiles.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace SK = Kernels::SYCL;

        namespace
        {
            /** @brief Holds a reported local memory and the budget a solve plans against. */
            struct BudgetRow
            {
                std::size_t reported; /**< Bytes the device reports. */
                std::size_t budget;   /**< The expected budget. */
            };

            /** @brief Holds a group solve's shape and value sizes and the bytes it requests. */
            struct GroupBytesRow
            {
                int64_t width;             /**< Steps of the block. */
                int64_t columns;           /**< Staged columns. */
                std::size_t wide_bytes;    /**< Bytes of one running value. */
                std::size_t element_bytes; /**< Bytes of one coefficient. */
                std::size_t bytes;         /**< The expected local bytes. */
            };

            /** @brief Holds a lane solve's shape and coefficient size and the bytes it requests. */
            struct LaneBytesRow
            {
                int64_t rows;              /**< Staged rows. */
                int64_t width;             /**< Steps of the block. */
                std::size_t element_bytes; /**< Bytes of one coefficient. */
                std::size_t bytes;         /**< The expected local bytes. */
            };

            /** @brief Holds a reported local memory, a block, a value size and the panels that fit. */
            struct PanelRow
            {
                std::size_t reported; /**< Bytes the device reports. */
                int64_t width;        /**< Steps of the block. */
                std::size_t bytes;    /**< Bytes of one value and of one coefficient. */
                int64_t columns;      /**< The expected columns of a group-solve panel. */
                int64_t rows;         /**< The expected rows of a lane-solve panel. */
            };

            /// @brief Names a row after its reported memory, its width and its value size.
            [[nodiscard]] std::string panel_row_name(const ::testing::TestParamInfo<PanelRow>& info)
            {
                return "Local" + std::to_string(info.param.reported) + "Width" +
                       std::to_string(static_cast<std::size_t>(info.param.width)) + "Bytes" +
                       std::to_string(info.param.bytes);
            }
        } // namespace

        /// @brief Derives the local budget of a solve from a reported local memory, one device at a time.
        class Small_SolveLocalMemoryBudget : public ::testing::TestWithParam<BudgetRow> {};

        /// @brief Tests that the budget is the reported memory less K_LOCAL_MEMORY_RESERVE, rounded down to the alignment.
        TEST_P(Small_SolveLocalMemoryBudget, TheBudgetLeavesTheReserveToTheBackend)
        {
            EXPECT_EQ(GetParam().budget, SK::solve_local_budget(gpu_with_local(GetParam().reported)));
        }

        INSTANTIATE_TEST_SUITE_P(Devices, Small_SolveLocalMemoryBudget,
                                 ::testing::Values(BudgetRow{49152, 48128}, BudgetRow{4096, 3072},
                                                   BudgetRow{1050, 16}, BudgetRow{1024, 0},
                                                   BudgetRow{0, 0}));

        /// @brief Counts the bytes of a group solve's two local arrays, one shape and element type at a time.
        class Small_SolveLocalMemoryGroupBytes : public ::testing::TestWithParam<GroupBytesRow> {};

        /// @brief Tests that a group solve requests its padded values and its padded panel of columns + 1 per step.
        TEST_P(Small_SolveLocalMemoryGroupBytes, AGroupSolveRequestsBothPaddedArrays)
        {
            const GroupBytesRow& row = GetParam();
            EXPECT_EQ(row.bytes, SK::group_solve_local_bytes(row.width, row.columns, row.wide_bytes,
                                                             row.element_bytes));
        }

        // Half carries a float; complex<double> at width 128 and 21 columns is the panel a 48 KiB device plans.
        INSTANTIATE_TEST_SUITE_P(
            ElementTypes, Small_SolveLocalMemoryGroupBytes,
            ::testing::Values(GroupBytesRow{37, 5, 4, 2, 160 + 448},
                              GroupBytesRow{128, 32, 4, 2, 512 + 8448},
                              GroupBytesRow{37, 5, 4, 4, 160 + 896},
                              GroupBytesRow{37, 5, 8, 8, 304 + 1776},
                              GroupBytesRow{37, 5, 16, 16, 592 + 3552},
                              GroupBytesRow{128, 21, 16, 16, 2048 + 45056},
                              GroupBytesRow{0, 5, 8, 8, 0}));

        /// @brief Tests that the arrays a group solve allocates hold one value per step and columns + 1 coefficients per step.
        TEST(Small_SolveLocalMemoryGroupArrays, TheArraysHoldAValueAndAPanelRowPerStep)
        {
            const SK::GroupSolveLocal local = SK::group_solve_local(37, 5);
            EXPECT_EQ(std::size_t{37}, local.solved);
            EXPECT_EQ(std::size_t{222}, local.panel);
        }

        /// @brief Counts the bytes of a lane solve's panel, one shape and element type at a time.
        class Small_SolveLocalMemoryLaneBytes : public ::testing::TestWithParam<LaneBytesRow> {};

        /// @brief Tests that a lane solve requests its padded panel of rows times width coefficients.
        TEST_P(Small_SolveLocalMemoryLaneBytes, ALaneSolveRequestsItsPaddedPanel)
        {
            const LaneBytesRow& row = GetParam();
            EXPECT_EQ(row.bytes, SK::lane_solve_local_bytes(row.rows, row.width, row.element_bytes));
        }

        INSTANTIATE_TEST_SUITE_P(ElementTypes, Small_SolveLocalMemoryLaneBytes,
                                 ::testing::Values(LaneBytesRow{32, 37, 2, 2368},
                                                   LaneBytesRow{3, 37, 4, 448},
                                                   LaneBytesRow{3, 37, 8, 896},
                                                   LaneBytesRow{23, 128, 16, 47104},
                                                   LaneBytesRow{0, 128, 8, 0}));

        /// @brief Sizes the panels of a block on a GPU of a reported local memory, one width at a time.
        class Small_SolveLocalMemoryPanel : public ::testing::TestWithParam<PanelRow> {};

        /// @brief Tests that a group-solve panel holds at most K_SOLVE_PANEL columns that fit the budget beside the padded values.
        TEST_P(Small_SolveLocalMemoryPanel, AGroupPanelFitsBesideTheSolvedValues)
        {
            const PanelRow& row = GetParam();
            EXPECT_EQ(row.columns, SK::group_panel_columns(gpu_with_local(row.reported), row.width,
                                                           row.bytes, row.bytes));
        }

        /// @brief Tests that a lane-solve panel holds at most K_SOLVE_PANEL whole rows that fit the budget.
        TEST_P(Small_SolveLocalMemoryPanel, ALanePanelHoldsWholeRows)
        {
            const PanelRow& row = GetParam();
            EXPECT_EQ(row.rows,
                      SK::lane_panel_rows(gpu_with_local(row.reported), row.width, row.bytes));
        }

        // A 48 KiB device plans against 48128 bytes, a 4 KiB one against 3072.
        INSTANTIATE_TEST_SUITE_P(
            Widths, Small_SolveLocalMemoryPanel,
            ::testing::Values(PanelRow{49152, 128, 8, 32, 32}, PanelRow{49152, 16, 8, 16, 16},
                              PanelRow{49152, 1024, 8, 3, 5}, PanelRow{49152, 2048, 8, 0, 2},
                              PanelRow{49152, 3072, 8, 0, 1}, PanelRow{49152, 6145, 8, 0, 0},
                              PanelRow{49152, 0, 8, 0, 0}, PanelRow{49152, 64, 16, 32, 32},
                              PanelRow{49152, 128, 16, 21, 23}, PanelRow{4096, 128, 8, 1, 3},
                              PanelRow{4096, 16, 8, 16, 16}, PanelRow{4096, 128, 16, 0, 1},
                              PanelRow{1024, 16, 8, 0, 0}),
            panel_row_name);

        namespace
        {
            /// @brief Holds the bytes of one value and of one coefficient, a width and a reported local memory.
            using FitRow = std::tuple<std::tuple<std::size_t, std::size_t>, int64_t, std::size_t>;
        } // namespace

        /// @brief Plans the panels of every element type at a reported local memory, one width at a time.
        class Small_SolveLocalMemoryFit : public ::testing::TestWithParam<FitRow> {};

        /// @brief Tests that a planned group panel requests no more than the budget and one more column would not fit.
        TEST_P(Small_SolveLocalMemoryFit, AGroupPanelIsTheWidestThatFits)
        {
            const auto [sizes, width, reported] = GetParam();
            const auto [wide, element] = sizes;
            const std::size_t budget = SK::solve_local_budget(gpu_with_local(reported));
            const int64_t columns =
                SK::group_panel_columns(gpu_with_local(reported), width, wide, element);
            const int64_t most = (width < SK::K_SOLVE_PANEL) ? width : SK::K_SOLVE_PANEL;

            EXPECT_TRUE(columns == 0 ||
                        SK::group_solve_local_bytes(width, columns, wide, element) <= budget);
            EXPECT_TRUE(columns == most ||
                        SK::group_solve_local_bytes(width, columns + 1, wide, element) > budget);
        }

        /// @brief Tests that a planned lane panel requests no more than the budget and one more row would not fit.
        TEST_P(Small_SolveLocalMemoryFit, ALanePanelIsTheTallestThatFits)
        {
            const auto [sizes, width, reported] = GetParam();
            const std::size_t element = std::get<1>(sizes);
            const std::size_t budget = SK::solve_local_budget(gpu_with_local(reported));
            const int64_t rows = SK::lane_panel_rows(gpu_with_local(reported), width, element);
            const int64_t most = (width < SK::K_SOLVE_PANEL) ? width : SK::K_SOLVE_PANEL;

            EXPECT_LE(SK::lane_solve_local_bytes(rows, width, element), budget);
            EXPECT_TRUE(rows == most ||
                        SK::lane_solve_local_bytes(rows + 1, width, element) > budget);
        }

        // Value and coefficient bytes of half (float, half), float, double and complex<float>, complex<double>.
        INSTANTIATE_TEST_SUITE_P(
            ElementTypes, Small_SolveLocalMemoryFit,
            ::testing::Combine(::testing::Values(std::make_tuple(std::size_t{4}, std::size_t{2}),
                                                 std::make_tuple(std::size_t{4}, std::size_t{4}),
                                                 std::make_tuple(std::size_t{8}, std::size_t{8}),
                                                 std::make_tuple(std::size_t{16}, std::size_t{16})),
                               ::testing::Values(int64_t{16}, int64_t{37}, int64_t{128},
                                                 int64_t{1024}),
                               ::testing::Values(std::size_t{4096}, std::size_t{49152})));
    } // namespace Test
} // namespace SushiBLAS
