/**************************************************************************/
/* test_functor_binding.cpp                                               */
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
 * @file test_functor_binding.cpp
 * @brief Tests Detail::declare_functor: the slot order of a bundle's bindings and a bare functor.
 * @author Mustafa Garip
 */

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>

#include <SushiBLAS/core/common.hpp>
#include <SushiBLAS/tensor/tensor.hpp>
#include <SushiBLAS/engine/operand_set.hpp>
#include <SushiBLAS/engine_fixture/host_engine_test.hpp>

#include <SushiBLAS/functor_map/read_binding.hpp>
#include <SushiBLAS/functor_map/write_binding.hpp>
#include <SushiBLAS/functor_map/update_binding.hpp>
#include <SushiBLAS/functor_map/functor_binding.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /// @brief Holds the operation name every check of this file reports under.
        constexpr const char* K_OPERATION = "functor_binding_test";

        /** @brief Gives each test a host engine. */
        class Small_FunctorBinding : public HostEngineTest
        {

        };

        TEST_F(Small_FunctorBinding, ABundleBindsItsReadsThenItsUpdatesThenItsWrites)
        {
            const Tensor r = engine->create_tensor({4}, Core::DataType::Float32);
            Tensor u = engine->create_tensor({4}, Core::DataType::Float32);
            Tensor w = engine->create_tensor({4}, Core::DataType::Float32);
            const auto fn = [](std::size_t, const float*, float*, float*) {};

            OperandSet operands;
            static_cast<void>(Dispatch::Detail::declare_functor(
                Dispatch::bind_writes(
                    Dispatch::bind_updates(Dispatch::bind_reads(fn, Dispatch::read_as<float>(r)),
                                           Dispatch::update_as<float>(u)),
                    Dispatch::write_as<float>(w)),
                operands, K_OPERATION));

            ASSERT_EQ(operands.bound_handles().size(), std::size_t{3});
            EXPECT_EQ(operands.bound_handles()[0], r.global_handle());
            EXPECT_EQ(operands.bound_handles()[1], u.global_handle());
            EXPECT_EQ(operands.bound_handles()[2], w.global_handle());
        }

        TEST(Small_FunctorBindingBare, ABareFunctorIsHeldAsItIsAndBindsNothing)
        {
            const auto fn = [](float element) { return element; };
            OperandSet operands;

            const auto op = Dispatch::Detail::declare_functor(fn, operands, K_OPERATION);

            static_assert(std::is_same_v<std::decay_t<decltype(op)>, std::decay_t<decltype(fn)>>,
                          "A bare functor declares nothing, so the task holds it unchanged.");
            EXPECT_TRUE(operands.bound_handles().empty());
        }
    } // namespace Test
} // namespace SushiBLAS
