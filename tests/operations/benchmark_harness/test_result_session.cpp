/**************************************************************************/
/* test_result_session.cpp                                                */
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
 * @file test_result_session.cpp
 * @brief Tests what a benchmark program leaves in its result stream while a session runs.
 * @author Mustafa Garip
 * @see tests/operations/benchmark_harness/README.md
 */

#include <optional>
#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include <SushiRuntime/api/runtime/runtime.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/engine.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/elementwise/elementwise.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/benchmark_harness/benchmark_harness.hpp>
#include <SushiBLAS/benchmark_harness/result_session.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief A lookup that finds no variable. */
            std::optional<std::string> no_variable(const char*)
            {
                return std::nullopt;
            }

            /** @brief Returns whether @p text holds @p part. */
            bool holds(const std::ostringstream& text, const std::string& part)
            {
                return text.str().find(part) != std::string::npos;
            }
        } // namespace

        TEST(Small_ResultSession, WithoutTheVariableNoSessionStarts)
        {
            EXPECT_EQ(Bench::ResultSession::start_from_environment("level1", no_variable), nullptr);
        }

        TEST(Small_ResultSession, ASessionIsTheCurrentOneUntilItGoes)
        {
            std::ostringstream text;
            {
                const Bench::ResultSession session(text, "level1");
                EXPECT_EQ(Bench::ResultSession::current(), &session);
            }
            EXPECT_EQ(Bench::ResultSession::current(), nullptr);
        }

        TEST(Small_ResultSession, APrintedRowIsRecordedWithTheUnitOfItsTable)
        {
            std::ostringstream text;
            std::ostringstream printed;
            const Bench::ResultSession session(text, "level1");
            const Bench::ResultTable table("GB/s", printed);

            table.print_row("Dot", Core::DataType::Float32, 4, Bench::Timing{0.5, 0.25}, 8.0, 2.0);

            EXPECT_TRUE(holds(text, "\"operation\":\"Dot\",\"dtype\":\"FLOAT32\",\"size\":4,"
                                    "\"wall_s\":[0.5],\"device_s\":[],\"work\":8.0,"
                                    "\"rate_unit\":\"GB/s\",\"rate_scale\":2.0"));
        }

        TEST(Small_ResultSession, TheGuardEndsTheStreamOfABodyThatReturns)
        {
            std::ostringstream text;
            const Bench::ResultSession session(text, "level1");

            static_cast<void>(Bench::run_guarded([](int, char**) {}, 0, nullptr));

            EXPECT_TRUE(holds(text, "{\"kind\":\"end\"}\n"));
        }

        TEST(Medium_ResultSession, ATimedRowStatesTheCostItsKernelStates)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            std::ostringstream text;
            std::ostringstream printed;
            Bench::ResultSession session(text, "level1");
            Engine engine(runtime);
            session.observe(runtime, TestEnvironment::queue().get_device(), "");
            const Bench::ResultTable table("GB/s", printed);
            Bench::RowTimer timer(runtime, engine, "level1", table);
            ElementwiseOps elementwise(timer.recorder());
            Tensor a = Bench::create_tensor(engine, {1024}, Core::DataType::Float32);
            Tensor b = Bench::create_tensor(engine, {1024}, Core::DataType::Float32);
            Tensor c = Bench::create_tensor(engine, {1024}, Core::DataType::Float32);
            Bench::fill_tensor(a, 1.0);
            Bench::fill_tensor(b, 1.0);

            timer.time("Add", Core::DataType::Float32, 1024, 12288.0, 1.0e9,
                       [&]() { elementwise.add(a, b, c); });

            EXPECT_TRUE(holds(text, "\"cost\":{\"operations\":1024.0,\"read_bytes\":8192.0,"
                                    "\"written_bytes\":4096.0},\"dispatches\":1.0,"));
        }

        TEST(Medium_ResultSession, ASectionFollowsTheOperationOfItsRows)
        {
            SushiRuntime::Runtime runtime = SushiRuntime::Runtime::create().value();
            std::ostringstream text;
            Bench::ResultSession session(text, "level1");
            session.observe(runtime, TestEnvironment::queue().get_device(), "ColumnMajor");

            session.begin("gemm", "FLOAT32", 8);

            EXPECT_TRUE(holds(text, "\"operation\":\"gemm ColumnMajor\""));
        }
    } // namespace Test
} // namespace SushiBLAS
