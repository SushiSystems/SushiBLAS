/**************************************************************************/
/* test_dispatch.cpp                                                      */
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
 * @file test_dispatch.cpp
 * @brief Tests the logic predicates on the host and a unary and a binary logic task, one instance per execution mode.
 * @author Mustafa Garip
 */

#include <complex>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/operation_id.hpp>

#include <SushiBLAS/engine/dispatch.hpp>
#include <SushiBLAS/engine/execution_mode.hpp>
#include <SushiBLAS/engine_fixture/sushiblas_test.hpp>
#include <SushiBLAS/execution_mode_sweep/execution_mode_sweep.hpp>
#include <SushiBLAS/tensor_expectations/tensor_readback.hpp>

#include <SushiBLAS/logic/dispatch.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Gives one where an element is not zero and zero elsewhere. */
        struct NotZeroIndicator
        {
            /** @brief Returns the indicator of one element. */
            template<typename T>
            T operator()(T x) const
            {
                return Dispatch::logic_not_zero(x) ? T(1) : T(0);
            }
        };

        /** @brief Gives one where two elements are equal and zero elsewhere. */
        struct EqualIndicator
        {
            /** @brief Returns the indicator of one pair of elements. */
            template<typename T>
            T operator()(T x, T y) const
            {
                return Dispatch::logic_equal(x, y) ? T(1) : T(0);
            }
        };

        TEST(Small_LogicPredicates, NotZeroHoldsForAnyNonzeroPartAndFailsForZero)
        {
            EXPECT_TRUE(Dispatch::logic_not_zero(std::complex<float>(0.0f, 1.0f)));
            EXPECT_FALSE(Dispatch::logic_not_zero(0.0));
        }

        TEST(Small_LogicPredicates, EqualComparesBothPartsOfAComplexValue)
        {
            EXPECT_TRUE(Dispatch::logic_equal(std::complex<double>(1, 2),
                                              std::complex<double>(1, 2)));
            EXPECT_FALSE(Dispatch::logic_equal(std::complex<double>(1, 2),
                                               std::complex<double>(1, 3)));
        }

        TEST(Small_LogicPredicates, LessIsTrueForASmallerLeftValue)
        {
            EXPECT_TRUE(Dispatch::logic_less(1, 2));
        }

        TEST(Small_LogicPredicates, GreaterEqualIsTrueForEqualValues)
        {
            EXPECT_TRUE(Dispatch::logic_greater_equal(2, 2));
        }

        TEST(Small_LogicPredicates, LessEqualIsFalseForALargerLeftValue)
        {
            EXPECT_FALSE(Dispatch::logic_less_equal(3, 2));
        }

        TEST(Small_LogicPredicates, GreaterIsTrueForALargerLeftValue)
        {
            EXPECT_TRUE(Dispatch::logic_greater(3, 2));
        }

        /** @brief Records logic tasks on the fixture's engine, once in each execution mode. */
        class Medium_LogicDispatch : public SushiBLASTest,
                                     public ::testing::WithParamInterface<ExecutionMode>
        {

        };

        TEST_P(Medium_LogicDispatch, UnaryTaskWritesOneWhereTheElementIsNotZero)
        {
            const Tensor a = create_initialized_tensor<float>({4}, {0, 2, -1, 2});
            Tensor not_zero = create_initialized_tensor<float>({4}, {9, 9, 9, 9});
            set_mode(GetParam());

            Dispatch::execute_logic_unary(recorder(), a, not_zero, "not_zero",
                                          SushiRuntime::OperationID(), NotZeroIndicator{});
            ASSERT_TRUE(recording->run().has_value());

            EXPECT_EQ(read_tensor<float>(not_zero), (std::vector<float>{0, 1, 1, 1}));
        }

        TEST_P(Medium_LogicDispatch, BinaryTaskWritesOneWhereThePairIsEqual)
        {
            const Tensor a = create_initialized_tensor<float>({4}, {0, 2, -1, 2});
            const Tensor b = create_initialized_tensor<float>({4}, {0, 1, -1, 3});
            Tensor equal = create_initialized_tensor<float>({4}, {9, 9, 9, 9});
            set_mode(GetParam());

            Dispatch::execute_logic_binary<Dispatch::Domain::All>(
                recorder(), a, b, equal, "equal", SushiRuntime::OperationID(), EqualIndicator{});
            ASSERT_TRUE(recording->run().has_value());

            EXPECT_EQ(read_tensor<float>(equal), (std::vector<float>{1, 0, 1, 0}));
        }

        INSTANTIATE_TEST_SUITE_P(
            , Medium_LogicDispatch, ::testing::ValuesIn(K_BOTH_MODES),
            [](const ::testing::TestParamInfo<ExecutionMode>& info)
            { return std::string(info.param == ExecutionMode::ForceReference ? "ForceReference"
                                                                           : "ForceSYCL"); });
    } // namespace Test
} // namespace SushiBLAS
