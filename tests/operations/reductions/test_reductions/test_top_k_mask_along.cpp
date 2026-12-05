/**************************************************************************/
/* test_top_k_mask_along.cpp                                              */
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
 * @file test_top_k_mask_along.cpp
 * @brief Tests ReductionOps::top_k_mask_along against hand-written masks in both execution modes.
 * @author Mustafa Garip
 */

#include <limits>
#include <vector>
#include <cstdint>
#include <stdexcept>

#include <gtest/gtest.h>

#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/reductions/reductions.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /// @brief A quiet NaN of FLOAT32.
            constexpr float K_NAN = std::numeric_limits<float>::quiet_NaN();

            /// @brief Both execution modes, each case runs in.
            const std::vector<ExecutionMode> K_MODES = {ExecutionMode::ForceReference,
                                                        ExecutionMode::ForceSYCL};
        } // namespace

        /** @brief Records top_k_mask_along over a FLOAT32 matrix. */
        class Medium_TopKMaskAlongTest : public SushiBLASTest
        {
            protected:
                /** @brief Returns the mask of the k largest of each row of a rows by cols matrix. */
                std::vector<float> mask_of(const std::vector<float>& matrix, int64_t rows,
                                           int64_t cols, int64_t k, ExecutionMode mode)
                {
                    auto t = create_initialized_tensor<float>({rows, cols}, matrix);
                    auto mask = create_initialized_tensor<float>(
                        {rows, cols}, std::vector<float>(matrix.size(), -7.0f));

                    set_mode(mode);
                    SushiBLAS::ReductionOps(recorder()).top_k_mask_along(t, k, mask);
                    recording->run().value();
                    return read_tensor<float>(mask);
                }
        };

        TEST_F(Medium_TopKMaskAlongTest, EachRowKeepsItsKLargest)
        {
            const std::vector<float> matrix = {0.5f, 3.0f, -1.0f, 2.0f,
                                               4.0f, -2.0f, 1.0f, 0.0f};
            const std::vector<float> expected = {0.0f, 1.0f, 0.0f, 1.0f,
                                                 1.0f, 0.0f, 1.0f, 0.0f};
            for (const ExecutionMode mode : K_MODES)
                EXPECT_EQ(mask_of(matrix, 2, 4, 2, mode), expected);
        }

        TEST_F(Medium_TopKMaskAlongTest, ATieKeepsTheLowestIndex)
        {
            const std::vector<float> matrix = {1.0f, 2.0f, 2.0f, 2.0f};
            const std::vector<float> expected = {0.0f, 1.0f, 1.0f, 0.0f};
            for (const ExecutionMode mode : K_MODES)
                EXPECT_EQ(mask_of(matrix, 1, 4, 2, mode), expected);
        }

        TEST_F(Medium_TopKMaskAlongTest, ANaNRanksAboveEveryNumber)
        {
            const std::vector<float> matrix = {5.0f, K_NAN, 1.0f};
            const std::vector<float> expected = {0.0f, 1.0f, 0.0f};
            for (const ExecutionMode mode : K_MODES)
                EXPECT_EQ(mask_of(matrix, 1, 3, 1, mode), expected);
        }

        TEST_F(Medium_TopKMaskAlongTest, AKOfZeroKeepsNothingAndAKPastTheRowKeepsAll)
        {
            const std::vector<float> matrix = {1.0f, 2.0f, 3.0f};
            for (const ExecutionMode mode : K_MODES)
            {
                EXPECT_EQ(mask_of(matrix, 1, 3, 0, mode), std::vector<float>(3, 0.0f));
                EXPECT_EQ(mask_of(matrix, 1, 3, 5, mode), std::vector<float>(3, 1.0f));
            }
        }

        TEST_F(Medium_TopKMaskAlongTest, RefusesAMaskOfAnotherShape)
        {
            auto t = create_initialized_tensor<float>({2, 3}, std::vector<float>(6, 1.0f));
            auto mask = create_initialized_tensor<float>({3, 2}, std::vector<float>(6, 0.0f));
            EXPECT_THROW(SushiBLAS::ReductionOps(recorder()).top_k_mask_along(t, 1, mask),
                         std::invalid_argument);
        }
    } // namespace Test
} // namespace SushiBLAS
