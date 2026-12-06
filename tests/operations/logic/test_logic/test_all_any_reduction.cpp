/**************************************************************************/
/* test_all_any_reduction.cpp                                             */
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
 * @file test_all_any_reduction.cpp
 * @brief Tests LogicOps::all and any as fixed-order counting reductions.
 * @author Mustafa Garip
 */

#include <vector>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <exception>

#include <gtest/gtest.h>
#include <sycl/sycl.hpp>
#include <SushiRuntime/api/data/residency.hpp>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/core/errors.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/reduction/reduce_1d.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/test_runner/test_environment.hpp>

#include <SushiBLAS/logic/logic.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Holds an element count the CPU and a GPU both fold in more than one work-group. */
            constexpr int64_t K_MULTI_GROUP = 2 * static_cast<int64_t>(Reduce::K_CPU_TWO_STAGE_MIN_ELEMENTS);

            static_assert(K_MULTI_GROUP > static_cast<int64_t>(Reduce::K_CPU_TWO_STAGE_MIN_ELEMENTS),
                          "K_MULTI_GROUP must reach the two-stage shape.");
        } // namespace

        /** @brief Records all and any over FLOAT32 data and reads their results back. */
        class Medium_AllAnyReduction : public SushiBLASTest
        {
            protected:
                /** @brief Returns the scalar FLOAT32 result all writes for @p data. */
                float run_all(const std::vector<float>& data)
                {
                    return run(data, true);
                }

                /** @brief Returns the scalar FLOAT32 result any writes for @p data. */
                float run_any(const std::vector<float>& data)
                {
                    return run(data, false);
                }

            private:
                /** @brief Records all or any over @p data, runs it and returns the result. */
                float run(const std::vector<float>& data, bool every)
                {
                    Tensor t = engine->create_tensor({static_cast<int64_t>(data.size())});
                    if (!data.empty())
                        TestEnvironment::queue()
                            .memcpy(t.data(), data.data(), data.size() * sizeof(float)).wait();
                    Tensor result = engine->create_tensor({1});

                    if (every)
                        SushiBLAS::LogicOps(recorder()).all(t, result);
                    else
                        SushiBLAS::LogicOps(recorder()).any(t, result);
                    recording->run().value();

                    float host = -1.0f;
                    TestEnvironment::queue().memcpy(&host, result.data(), sizeof(float)).wait();
                    return host;
                }
        };

        /**
         * @brief Tests that all and any give the exact answer when the fold spans more than one
         *        work-group, the shape whose combine order sycl::reduction left unspecified.
         * @see tests/operations/logic/README.md
         */
        TEST_F(Medium_AllAnyReduction, AllAndAnyFoldMoreThanOneWorkGroupInAFixedCombineOrder)
        {
            std::vector<float> ones(static_cast<std::size_t>(K_MULTI_GROUP), 1.0f);
            std::vector<float> last_zero = ones;
            last_zero.back() = 0.0f;
            std::vector<float> zeros(static_cast<std::size_t>(K_MULTI_GROUP), 0.0f);
            std::vector<float> last_one = zeros;
            last_one.back() = 1.0f;

            EXPECT_EQ(1.0f, run_all(ones));
            EXPECT_EQ(0.0f, run_all(last_zero));
            EXPECT_EQ(0.0f, run_any(zeros));
            EXPECT_EQ(1.0f, run_any(last_one));
        }

        /**
         * @brief Tests that all of an empty tensor is 1 and any of it is 0.
         * @see tests/operations/logic/README.md
         */
        TEST_F(Medium_AllAnyReduction, AllOfAnEmptyTensorIsOneAndAnyIsZero)
        {
            EXPECT_EQ(1.0f, run_all({}));
            EXPECT_EQ(0.0f, run_any({}));
        }

        /** @brief Builds a FLOAT32 input in device-only USM under ForceReference. */
        class Medium_AllAnyReductionDeviceOnly : public SushiBLASTest
        {
            protected:
                /** @brief Builds the device-only input, or skips on a device without such USM. */
                void SetUp() override
                {
                    SushiBLASTest::SetUp();
                    device_input_ = make_device_tensor();
                    if (!device_input_)
                        GTEST_SKIP() << "This device offers no device-only USM.";
                    set_mode(ExecutionMode::ForceReference);
                }

                /** @brief Holds a four-element FLOAT32 tensor in device-only USM. */
                std::optional<Tensor> device_input_;

            private:
                /** @brief Returns a four-element tensor in device-only USM, or nothing without such USM. */
                std::optional<Tensor> make_device_tensor()
                {
                    try
                    {
                        Tensor t = engine->create_tensor({4}, Core::DataType::Float32,
                                                         SushiRuntime::Residency::Device);
                        const sycl::context context = TestEnvironment::queue().get_context();
                        if (sycl::get_pointer_type(t.data(), context) != sycl::usm::alloc::device)
                            return std::nullopt;
                        return t;
                    }
                    catch (const std::exception&)
                    {
                        return std::nullopt;
                    }
                }
        };

        /**
         * @brief Tests that all refuses a device-only input under ForceReference, whose host fold
         *        cannot read it.
         * @see tests/operations/logic/README.md
         */
        TEST_F(Medium_AllAnyReductionDeviceOnly, AllRefusesADeviceOnlyInputUnderForceReference)
        {
            Tensor result = engine->create_tensor({1});

            EXPECT_THROW(SushiBLAS::LogicOps(recorder()).all(*device_input_, result),
                         UnsupportedExecution);
        }

        /**
         * @brief Tests that any refuses a device-only input under ForceReference, whose host fold
         *        cannot read it.
         * @see tests/operations/logic/README.md
         */
        TEST_F(Medium_AllAnyReductionDeviceOnly, AnyRefusesADeviceOnlyInputUnderForceReference)
        {
            Tensor result = engine->create_tensor({1});

            EXPECT_THROW(SushiBLAS::LogicOps(recorder()).any(*device_input_, result),
                         UnsupportedExecution);
        }

    } // namespace Test
} // namespace SushiBLAS
