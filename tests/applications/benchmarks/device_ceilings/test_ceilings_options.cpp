/**************************************************************************/
/* test_ceilings_options.cpp                                              */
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
 * @file test_ceilings_options.cpp
 * @brief Tests the command line of the device_ceilings program: defaults, every option and every refusal.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <ceilings_options.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Parses the arguments after a program name. */
            Ceilings::ParseResult parse(const std::vector<const char*>& arguments)
            {
                std::vector<const char*> argv = {"device_ceilings"};
                argv.insert(argv.end(), arguments.begin(), arguments.end());
                return Ceilings::parse_options(static_cast<int>(argv.size()), argv.data());
            }
        } // namespace

        TEST(Small_CeilingsOptions, NoArgumentGivesTheDefaultProtocol)
        {
            const Ceilings::ParseResult result = parse({});

            ASSERT_TRUE(result.ok);
            EXPECT_EQ(result.options.device, std::size_t{0});
            EXPECT_EQ(result.options.out, ".");
            EXPECT_EQ(result.options.runs, 5U);
            EXPECT_EQ(result.options.warmup, 2U);
            EXPECT_DOUBLE_EQ(result.options.warmup_ms, 3000.0);
            EXPECT_DOUBLE_EQ(result.options.min_span_ms, 10.0);
            EXPECT_DOUBLE_EQ(result.options.spread_limit, 0.05);
            EXPECT_EQ(result.options.stream_mib, std::size_t{256});
        }

        TEST(Small_CeilingsOptions, NoArgumentAsksForTheCeilingsFile)
        {
            const Ceilings::ParseResult result = parse({});

            EXPECT_FALSE(result.options.list);
            EXPECT_EQ(result.options.survey, Ceilings::Survey::None);
        }

        TEST(Small_CeilingsOptions, ListTakesNoValue)
        {
            const Ceilings::ParseResult result = parse({"--list", "--runs", "7"});

            ASSERT_TRUE(result.ok) << result.message;
            EXPECT_TRUE(result.options.list);
            EXPECT_EQ(result.options.runs, 7U);
        }

        TEST(Small_CeilingsOptions, ASurveyIsNamedFullOrDrift)
        {
            EXPECT_EQ(parse({"--survey", "full"}).options.survey, Ceilings::Survey::Full);
            EXPECT_EQ(parse({"--survey", "drift"}).options.survey, Ceilings::Survey::Drift);
            EXPECT_EQ(parse({"--survey", "none"}).message, "--survey does not accept 'none'");
        }

        TEST(Small_CeilingsOptions, EveryOptionTakesItsValue)
        {
            const Ceilings::ParseResult result =
                parse({"--device", "1", "--out", "folder", "--runs", "7", "--warmup", "3",
                       "--warmup-ms", "40", "--min-span-ms", "20.5", "--spread-limit", "0.1",
                       "--stream-mib", "64"});

            ASSERT_TRUE(result.ok) << result.message;
            EXPECT_EQ(result.options.device, std::size_t{1});
            EXPECT_EQ(result.options.out, "folder");
            EXPECT_EQ(result.options.runs, 7U);
            EXPECT_EQ(result.options.warmup, 3U);
            EXPECT_DOUBLE_EQ(result.options.warmup_ms, 40.0);
            EXPECT_DOUBLE_EQ(result.options.min_span_ms, 20.5);
            EXPECT_DOUBLE_EQ(result.options.spread_limit, 0.1);
            EXPECT_EQ(result.options.stream_mib, std::size_t{64});
        }

        TEST(Small_CeilingsOptions, AHelpRequestIsNotARunButSetsTheHelpFlag)
        {
            const Ceilings::ParseResult result = parse({"--help"});

            EXPECT_FALSE(result.ok);
            EXPECT_TRUE(result.help);
        }

        TEST(Small_CeilingsOptions, RefusesAnUnknownOption)
        {
            const Ceilings::ParseResult result = parse({"--frobnicate", "1"});

            EXPECT_FALSE(result.ok);
            EXPECT_FALSE(result.help);
            EXPECT_NE(result.message.find("--frobnicate"), std::string::npos);
        }

        TEST(Small_CeilingsOptions, RefusesAnOptionWithNoValue)
        {
            const Ceilings::ParseResult result = parse({"--runs"});

            EXPECT_FALSE(result.ok);
            EXPECT_NE(result.message.find("needs a value"), std::string::npos);
        }

        /** @brief Names one option and the value the parser refuses for it. */
        struct RefusedValueRow
        {
            const char* name;                    /**< The row name a failure shows. */
            std::vector<const char*> arguments;  /**< The arguments after the program name. */
        };

        /** @brief Returns one row per option value outside its range. */
        std::vector<RefusedValueRow> refused_value_rows()
        {
            return {{"RunsOfZero", {"--runs", "0"}},
                    {"NegativeDevice", {"--device", "-1"}},
                    {"NonNumericDevice", {"--device", "one"}},
                    {"MinSpanOfZero", {"--min-span-ms", "0"}},
                    {"NegativeSpreadLimit", {"--spread-limit", "-0.1"}},
                    {"StreamOfZeroMiB", {"--stream-mib", "0"}},
                    {"EmptyOutFolder", {"--out", ""}}};
        }

        /** @brief Runs one row of refused_value_rows(). */
        class Small_CeilingsRefusedValue : public ::testing::TestWithParam<RefusedValueRow>
        {

        };

        TEST_P(Small_CeilingsRefusedValue, IsRefused)
        {
            EXPECT_FALSE(parse(GetParam().arguments).ok);
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_CeilingsRefusedValue, ::testing::ValuesIn(refused_value_rows()),
            [](const ::testing::TestParamInfo<RefusedValueRow>& info)
            { return std::string(info.param.name); });

        TEST(Small_CeilingsOptions, AWarmupOfZeroIsAccepted)
        {
            const Ceilings::ParseResult result = parse({"--warmup", "0"});

            ASSERT_TRUE(result.ok) << result.message;
            EXPECT_EQ(result.options.warmup, 0U);
        }
    } // namespace Test
} // namespace SushiBLAS
