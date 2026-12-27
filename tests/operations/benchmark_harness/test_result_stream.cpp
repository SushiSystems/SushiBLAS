/**************************************************************************/
/* test_result_stream.cpp                                                 */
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
 * @file test_result_stream.cpp
 * @brief Tests the line ResultStream writes for each kind of result.
 * @author Mustafa Garip
 * @see tests/operations/benchmark_harness/README.md
 */

#include <sstream>
#include <string>

#include <gtest/gtest.h>

#include <SushiProfiler/json/json_value.hpp>

#include <SushiBLAS/launch/kernel_variant.hpp>
#include <SushiBLAS/benchmark_harness/device_identity.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>
#include <SushiBLAS/benchmark_harness/result_row.hpp>
#include <SushiBLAS/benchmark_harness/result_stream.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Opens a stream on a text and drops its first line from what line() returns. */
            class Small_ResultStream : public ::testing::Test
            {
                protected:
                    /** @brief Returns what was written after the first line, without its newline. */
                    [[nodiscard]] std::string line() const
                    {
                        const std::string all = text_.str();
                        const std::string rest = all.substr(all.find('\n') + 1);
                        return rest.substr(0, rest.size() - 1);
                    }

                    /// @brief Where the stream writes.
                    std::ostringstream text_;

                    /// @brief The stream under test.
                    Bench::ResultStream stream_{text_, {"level1", "SushiBLAS", "1.2.3", "release"}};
            };
        } // namespace

        TEST_F(Small_ResultStream, TheFirstLineNamesTheFormatAndTheProgram)
        {
            EXPECT_EQ(text_.str(),
                      "{\"kind\":\"stream\",\"format\":\"sushi.bench_results\",\"format_version\":2,"
                      "\"program\":\"level1\",\"project\":\"SushiBLAS\","
                      "\"project_version\":\"1.2.3\",\"build\":\"release\"}\n");
        }

        TEST_F(Small_ResultStream, ADeviceStatesItsSelectionAndItsFacts)
        {
            Bench::DeviceIdentity device;
            device.index = 1;
            device.name = "Alpha";
            device.selector_variable = "SELECT";
            device.selector = "cuda:0";
            device.facts.set("is_cpu", SushiProfiler::JsonValue::boolean(false));

            stream_.device(device);

            EXPECT_EQ(line(), "{\"kind\":\"device\",\"index\":1,\"name\":\"Alpha\","
                              "\"selection\":{\"SELECT\":\"cuda:0\"},"
                              "\"facts\":{\"is_cpu\":false}}");
        }

        TEST_F(Small_ResultStream, ABeginNamesTheRow)
        {
            stream_.begin("Dot", "FLOAT32", 1024);

            EXPECT_EQ(line(), "{\"kind\":\"begin\",\"operation\":\"Dot\",\"dtype\":\"FLOAT32\","
                              "\"size\":1024}");
        }

        TEST_F(Small_ResultStream, ARowStatesItsSamplesItsRateAndItsWork)
        {
            Bench::ResultRow row{"Dot", "FLOAT32", 4, {0.5, 0.25}, {0.125}, 8.0, "GB/s", 2.0, {}};
            row.ran.cost = Bench::RowCost{8.0, 32.0, 4.0};
            row.ran.dispatches = 1.0;
            row.ran.kernels = {"dot"};
            row.ran.variants = {Device::KernelVariant::GemmPacked};

            stream_.row(row);

            EXPECT_EQ(line(), "{\"kind\":\"measurement\",\"operation\":\"Dot\","
                              "\"dtype\":\"FLOAT32\",\"size\":4,\"wall_s\":[0.5,0.25],"
                              "\"device_s\":[0.125],\"work\":8.0,\"rate_unit\":\"GB/s\","
                              "\"rate_scale\":2.0,\"cost\":{\"operations\":8.0,"
                              "\"read_bytes\":32.0,\"written_bytes\":4.0},\"dispatches\":1.0,"
                              "\"kernels\":[\"dot\"],\"variants\":[\"GemmPacked\"],"
                              "\"matrix_unit\":false,\"full_speed\":true}");
        }

        TEST_F(Small_ResultStream, ARowTheDeviceSlowedDownInSaysSo)
        {
            Bench::ResultRow row;
            row.full_speed = false;

            stream_.row(row);

            EXPECT_NE(line().find("\"full_speed\":false"), std::string::npos);
        }

        TEST_F(Small_ResultStream, ARowOfAProductOnTheMatrixUnitsSaysSo)
        {
            Bench::ResultRow row;
            row.ran.variants = {Device::KernelVariant::GemmJointMatrix,
                                Device::KernelVariant::GemmDepthSliced};

            stream_.row(row);

            EXPECT_NE(line().find("\"variants\":[\"GemmJointMatrix\",\"GemmDepthSliced\"],"
                                  "\"matrix_unit\":true"),
                      std::string::npos);
        }

        TEST_F(Small_ResultStream, ARowWithNoStatedCostWritesNull)
        {
            stream_.row(Bench::ResultRow{"Dot", "FLOAT32", 4, {0.5}, {}, 8.0, "GB/s", 2.0, {}});

            EXPECT_NE(line().find("\"cost\":null"), std::string::npos);
        }

        TEST_F(Small_ResultStream, APropertyWithNoTypeAndNoSizeWritesNullForBoth)
        {
            Bench::PropertyRow property;
            property.name = "launch";
            property.unit = "s";
            property.value = 0.5;
            property.samples = {0.5};

            stream_.property(property);

            EXPECT_EQ(line(), "{\"kind\":\"characteristic\",\"name\":\"launch\",\"unit\":\"s\","
                              "\"value\":0.5,\"dtype\":null,\"size\":null,\"samples\":[0.5]}");
        }

        TEST_F(Small_ResultStream, ASkipStatesItsReason)
        {
            stream_.skip("Dot", "HALF", "no fp16");

            EXPECT_EQ(line(), "{\"kind\":\"skip\",\"operation\":\"Dot\",\"dtype\":\"HALF\","
                              "\"reason\":\"no fp16\"}");
        }

        TEST_F(Small_ResultStream, AnErrorStatesItsMessage)
        {
            stream_.error("out of memory");

            EXPECT_EQ(line(), "{\"kind\":\"error\",\"message\":\"out of memory\"}");
        }

        TEST_F(Small_ResultStream, TheLastLineSaysTheStreamIsWhole)
        {
            stream_.end();

            EXPECT_EQ(line(), "{\"kind\":\"end\"}");
        }
    } // namespace Test
} // namespace SushiBLAS
