/**************************************************************************/
/* test_select_rows.cpp                                                   */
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
 * @file test_select_rows.cpp
 * @brief Tests RowIndexOps::select_rows against hand-written rows in both execution modes.
 * @author Mustafa Garip
 */

#include <limits>
#include <vector>
#include <cstdint>
#include <stdexcept>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>

#include <SushiBLAS/gather/gather.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief Both execution modes, each case runs in.
            const std::vector<ExecutionMode> K_MODES = {ExecutionMode::ForceReference,
                                                        ExecutionMode::ForceSYCL};

            /** @brief Holds what select_rows wrote: the index and the count. */
            struct Selection
            {
                std::vector<int32_t> index; /**< The slots of the index. */
                int32_t count = 0;          /**< The slots that hold a selected row. */
            };
        } // namespace

        /** @brief Records select_rows over a FLOAT32 mask. */
        class Medium_SelectRowsTest : public SushiBLASTest
        {
            protected:
                /** @brief Returns the selection of mask into an index of capacity slots. */
                Selection select(const std::vector<float>& mask_values, int64_t capacity,
                                 ExecutionMode mode)
                {
                    auto mask = create_initialized_tensor<float>(
                        {static_cast<int64_t>(mask_values.size())}, mask_values);
                    auto index = create_initialized_tensor<int32_t>(
                        {capacity}, std::vector<int32_t>(static_cast<std::size_t>(capacity), -9));
                    auto count = create_initialized_tensor<int32_t>({1}, {-9});

                    set_mode(mode);
                    RowIndexOps(recorder()).select_rows(mask, index, count);
                    recording->run().value();
                    return {read_tensor<int32_t>(index), read_tensor<int32_t>(count)[0]};
                }
        };

        TEST_F(Medium_SelectRowsTest, TheSelectedRowsComeAscendingAndTheRestHoldTheRowCount)
        {
            const std::vector<float> mask = {0.0f, 1.0f, 0.0f, 0.5f, 1.0f};
            for (const ExecutionMode mode : K_MODES)
            {
                const Selection got = select(mask, 4, mode);
                EXPECT_EQ(got.index, (std::vector<int32_t>{1, 3, 4, 5}));
                EXPECT_EQ(got.count, 3);
            }
        }

        TEST_F(Medium_SelectRowsTest, AFullIndexKeepsTheFirstRows)
        {
            const std::vector<float> mask = {1.0f, 1.0f, 0.0f, 1.0f};
            for (const ExecutionMode mode : K_MODES)
            {
                const Selection got = select(mask, 2, mode);
                EXPECT_EQ(got.index, (std::vector<int32_t>{0, 1}));
                EXPECT_EQ(got.count, 2);
            }
        }

        TEST_F(Medium_SelectRowsTest, ANaNSelectsItsRowAndAnEmptyMaskSelectsNone)
        {
            const float nan = std::numeric_limits<float>::quiet_NaN();
            for (const ExecutionMode mode : K_MODES)
            {
                const Selection with_nan = select({0.0f, nan}, 2, mode);
                EXPECT_EQ(with_nan.index, (std::vector<int32_t>{1, 2}));
                EXPECT_EQ(with_nan.count, 1);

                const Selection none = select({0.0f, 0.0f, 0.0f}, 2, mode);
                EXPECT_EQ(none.index, (std::vector<int32_t>{3, 3}));
                EXPECT_EQ(none.count, 0);
            }
        }

        TEST_F(Medium_SelectRowsTest, RefusesAnINT64Index)
        {
            auto mask = create_initialized_tensor<float>({2}, {1.0f, 0.0f});
            auto index = engine->create_tensor({2}, Core::DataType::Int64);
            auto count = engine->create_tensor({1}, Core::DataType::Int32);
            EXPECT_THROW(RowIndexOps(recorder()).select_rows(mask, index, count),
                         std::invalid_argument);
        }
    } // namespace Test
} // namespace SushiBLAS
