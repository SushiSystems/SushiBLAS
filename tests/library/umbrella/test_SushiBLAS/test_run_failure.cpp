/**************************************************************************/
/* test_run_failure.cpp                                                   */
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
 * @file test_run_failure.cpp
 * @brief Tests what a run of a test-owned graph returns and leaves behind when a body throws.
 * @author Mustafa Garip
 */

#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/blas/blas.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine/task_description.hpp>
#include <SushiBLAS/engine/task_recorder.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/tensor_expectations/tensor_comparison.hpp>
#include <SushiBLAS/tensor_expectations/tensor_fill.hpp>
using namespace SushiBLAS;
using namespace SushiBLAS::Test;

namespace
{
    /// @brief Holds the sentence the throwing body throws.
    constexpr const char* K_BODY_MESSAGE = "the body refused to run";

    /** @brief Records a task that declares a write of target and throws when it runs. */
    void record_throwing_task(TaskRecorder& recorder, const Tensor& target)
    {
        using namespace SushiRuntime::Literals;

        TaskDescription description;
        description.name = "test.throwing_body";
        description.operation = "test.throwing_body"_op;

        OperandSet operands;
        operands.writes(target);

        recorder.record_pair(
            description, operands, "Test operation",
            [](const auto&, const std::vector<sycl::event>&) -> sycl::event
            {
                throw std::runtime_error(K_BODY_MESSAGE);
            });
    }
} // namespace

/// @brief Fixture for the tests of a run that fails.
class Medium_RunFailureTest : public SushiBLASTest
{

};

/** @brief Tests that a body that throws makes the run return KernelFailed with its message. */
TEST_F(Medium_RunFailureTest, AThrowingBodyReturnsKernelFailedWithItsMessage)
{
    auto y = engine->create_tensor({4});
    record_throwing_task(recorder(), y);

    const SushiRuntime::Result<void> ran = recording->run();

    ASSERT_FALSE(ran.has_value());
    EXPECT_EQ(SushiRuntime::ErrorCode::KernelFailed, ran.error().code);
    EXPECT_NE(std::string::npos, ran.error().message.find(K_BODY_MESSAGE))
        << "message: " << ran.error().message;
    EXPECT_NE(std::string::npos, ran.error().message.find("test.throwing_body"))
        << "message: " << ran.error().message;
}

/**
 * @brief Tests that a failed run drops its tasks, so the next run leaves the output unchanged,
 *        and that the graph then records and runs a valid operation.
 */
TEST_F(Medium_RunFailureTest, TheGraphRunsAgainAfterAFailedRun)
{
    auto x = engine->create_tensor({4});
    auto y = engine->create_tensor({4});
    fill_tensor(x, {1.0f, 2.0f, 3.0f, 4.0f});
    fill_tensor(y, {10.0f, 20.0f, 30.0f, 40.0f});
    record_throwing_task(recorder(), y);
    ASSERT_FALSE(recording->run().has_value());

    // A throwing task still on the graph would fail this run too.
    ASSERT_TRUE(recording->run().has_value());
    expect_tensor_equal(y, {10.0f, 20.0f, 30.0f, 40.0f});

    BLASOps(recorder()).axpy(2.0, x, y);
    const SushiRuntime::Result<void> ran = recording->run();

    ASSERT_TRUE(ran.has_value()) << ran.error().message;
    // 2 * {1, 2, 3, 4} + {10, 20, 30, 40}.
    expect_tensor_equal(y, {12.0f, 24.0f, 36.0f, 48.0f});
}
