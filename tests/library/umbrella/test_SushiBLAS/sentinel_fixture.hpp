/**************************************************************************/
/* sentinel_fixture.hpp                                                   */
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
 * @file sentinel_fixture.hpp
 * @brief Declares the fixture and rows the regression sentinels share.
 * @author Mustafa Garip
 */

#pragma once

#include <string>
#include <vector>
#include <algorithm>

#include <gtest/gtest.h>
#include <SushiRuntime/core/sushi_ptr.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Names one execution mode a sentinel runs under. */
        struct ModeRow
        {
            /** @brief The row name, which gtest takes as the suffix of the test. */
            std::string name;

            /** @brief The mode the row runs under. */
            ExecutionMode mode;
        };

        /** @brief Returns the two modes that pick a kernel: ForceSYCL and ForceReference. */
        inline std::vector<ModeRow> kernel_modes()
        {
            return {{"ForceSYCL", ExecutionMode::ForceSYCL},
                    {"ForceReference", ExecutionMode::ForceReference}};
        }

        /** @brief Names a mode row by its name. */
        inline std::string mode_row_name(const ::testing::TestParamInfo<ModeRow>& info)
        {
            return info.param.name;
        }

        /** @brief Reports whether set holds a region with the base and offset of r. */
        inline bool contains(const std::vector<SushiRuntime::BufferRegion>& set,
                             const SushiRuntime::BufferRegion& r)
        {
            return std::any_of(set.begin(), set.end(),
                               [&](const auto& e) { return e.base == r.base && e.offset == r.offset; });
        }

        /** @brief Gives each sentinel an engine and the fp64 scalar helpers. */
        class Medium_Sentinel : public SushiBLASTest
        {
            protected:
                /** @brief Alpha of the fp64 sentinels: a double holds it, a float rounds it to 1.0. */
                static constexpr double K_WIDE_ALPHA = 1.0 + 0x1p-30;

                /** @brief Returns a FLOAT64 tensor of one element that starts at value. */
                Tensor double_scalar(double value)
                {
                    Tensor t = engine->create_tensor({1}, Core::DataType::Float64);
                    TestEnvironment::queue().memcpy(t.data(), &value, sizeof(double)).wait();
                    return t;
                }

                /** @brief Returns the one FLOAT64 element of t. */
                static double double_of(const Tensor& t)
                {
                    double host = 0.0;
                    TestEnvironment::queue().memcpy(&host, t.data(), sizeof(double)).wait();
                    return host;
                }
        };
    } // namespace Test
} // namespace SushiBLAS
