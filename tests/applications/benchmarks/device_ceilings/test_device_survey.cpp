/**************************************************************************/
/* test_device_survey.cpp                                                 */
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
 * @file test_device_survey.cpp
 * @brief Tests which properties a survey measures and that they reach the result stream.
 * @author Mustafa Garip
 * @see tests/applications/benchmarks/device_ceilings/README.md
 */

#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include <SushiBLAS/test_runner/test_environment.hpp>
#include <SushiBLAS/benchmark_harness/property_row.hpp>
#include <SushiBLAS/benchmark_harness/result_stream.hpp>

#include <ceilings_options.hpp>
#include <characteristic_probe.hpp>
#include <device_meter.hpp>
#include <device_survey.hpp>

#include "applications/benchmarks/device_ceilings/quick_protocol.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns the names of a survey's probes. */
            std::vector<std::string> names_of(Ceilings::Survey survey)
            {
                std::vector<std::string> names;
                for (const auto& probe : Ceilings::probes_of(survey))
                    names.emplace_back(probe->name());
                return names;
            }

            /** @brief A probe whose measurement throws. */
            class FailingProbe final : public Ceilings::CharacteristicProbe
            {
                public:
                    [[nodiscard]] const char* name() const noexcept override
                    {
                        return "failing";
                    }

                    [[nodiscard]] std::vector<Bench::PropertyRow>
                    measure(Ceilings::DeviceMeter&) override
                    {
                        throw std::runtime_error("no memory");
                    }
            };

            /** @brief A probe of a property the device does not have. */
            class ForeignProbe final : public Ceilings::CharacteristicProbe
            {
                public:
                    [[nodiscard]] const char* name() const noexcept override
                    {
                        return "foreign";
                    }

                    [[nodiscard]] bool applies_to(Ceilings::DeviceMeter&) const override
                    {
                        return false;
                    }

                    [[nodiscard]] std::vector<Bench::PropertyRow>
                    measure(Ceilings::DeviceMeter&) override
                    {
                        throw std::logic_error("the probe does not apply");
                    }
            };

            /** @brief A probe that measures one fixed row. */
            class FixedProbe final : public Ceilings::CharacteristicProbe
            {
                public:
                    [[nodiscard]] const char* name() const noexcept override
                    {
                        return "fixed";
                    }

                    [[nodiscard]] std::vector<Bench::PropertyRow>
                    measure(Ceilings::DeviceMeter&) override
                    {
                        Bench::PropertyRow row;
                        row.name = name();
                        row.unit = "s";
                        return {row};
                    }
            };
        } // namespace

        TEST(Small_DeviceSurvey, AFullSurveyMeasuresEveryProperty)
        {
            EXPECT_EQ(names_of(Ceilings::Survey::Full),
                      (std::vector<std::string>{"compute", "matrix_compute", "copy_bandwidth",
                                                "read_bandwidth", "access_latency", "launch",
                                                "round_trip", "upload", "download"}));
        }

        TEST(Small_DeviceSurvey, ADriftSurveyMeasuresTheTwoCeilings)
        {
            EXPECT_EQ(names_of(Ceilings::Survey::Drift),
                      (std::vector<std::string>{"compute", "copy_bandwidth"}));
        }

        TEST(Medium_DeviceSurvey, AProbeThatFailsLeavesAnErrorAndTheNextOneRuns)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());
            std::ostringstream text;
            Bench::ResultStream stream(text, {"p", "SushiBLAS", "1", "release"});
            Ceilings::ProbeList probes;
            probes.push_back(std::make_unique<FailingProbe>());
            probes.push_back(std::make_unique<FixedProbe>());

            Ceilings::run_survey(probes, meter, stream);

            EXPECT_NE(text.str().find("\"message\":\"failing: no memory\""), std::string::npos);
            EXPECT_NE(text.str().find("\"name\":\"fixed\""), std::string::npos);
        }

        TEST(Medium_DeviceSurvey, AProbeThatDoesNotApplyLeavesNoLine)
        {
            Ceilings::DeviceMeter meter(TestEnvironment::runtime(), quick_protocol());
            std::ostringstream text;
            Bench::ResultStream stream(text, {"p", "SushiBLAS", "1", "release"});
            const std::string before = text.str();
            Ceilings::ProbeList probes;
            probes.push_back(std::make_unique<ForeignProbe>());

            Ceilings::run_survey(probes, meter, stream);

            EXPECT_EQ(text.str(), before);
        }
    } // namespace Test
} // namespace SushiBLAS
