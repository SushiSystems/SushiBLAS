/**************************************************************************/
/* test_sushiblas_test.cpp                                                */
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
 * @file test_sushiblas_test.cpp
 * @brief Tests that SushiBLASTest gives each test a row-major engine, a graph and initialised
 *        tensors.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>

#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Runs the fixture under its own suite name. */
        class Medium_SushiBLASTest : public SushiBLASTest
        {

        };

        TEST_F(Medium_SushiBLASTest, ReinitRebuildsTheEngineInAnotherLayout)
        {
            reinit_engine(Core::Layout::ColumnMajor);

            EXPECT_EQ(engine->layout(), Core::Layout::ColumnMajor);
        }

        TEST_F(Medium_SushiBLASTest, ReinitGivesTheNewEngineAFreshGraph)
        {
            reinit_engine(Core::Layout::ColumnMajor);

            ASSERT_TRUE(recording);
            EXPECT_TRUE(recording->is_empty());
        }

        TEST_F(Medium_SushiBLASTest, ReinitGivesTheRecorderTheModeOfTheNewEngine)
        {
            set_mode(ExecutionMode::ForceReference);

            reinit_engine(Core::Layout::ColumnMajor);

            EXPECT_EQ(recorder().mode(), engine->mode());
        }

        TEST_F(Medium_SushiBLASTest, SetModeReachesTheEngine)
        {
            set_mode(ExecutionMode::ForceReference);

            EXPECT_EQ(engine->mode(), ExecutionMode::ForceReference);
        }

        TEST_F(Medium_SushiBLASTest, SetModeReachesTheRecorder)
        {
            set_mode(ExecutionMode::ForceReference);

            EXPECT_EQ(recorder().mode(), ExecutionMode::ForceReference);
        }

        TEST_F(Medium_SushiBLASTest, AnInitialisedTensorHoldsTheHostValues)
        {
            const std::vector<int32_t> values{4, -5, 6};
            const Tensor tensor = create_initialized_tensor<int32_t>({3}, values);

            EXPECT_EQ(tensor.dtype, Core::DataType::Int32);
            EXPECT_EQ(read_tensor<int32_t>(tensor), values);
        }
    } // namespace Test
} // namespace SushiBLAS
