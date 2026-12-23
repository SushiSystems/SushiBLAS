/**************************************************************************/
/* test_gemm_epilogue_binding.cpp                                         */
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
 * @file test_gemm_epilogue_binding.cpp
 * @brief Tests that a bound GEMM epilogue hands its functor the addresses the run's table holds.
 * @author Mustafa Garip
 */

#include <array>
#include <cstdint>
#include <type_traits>

#include <gtest/gtest.h>
#include <SushiRuntime/handle/bound_operands.hpp>

#include <SushiBLAS/blas_seam_kernels/level3/gemm_epilogue.hpp>
#include <SushiBLAS/engine/operand_binding.hpp>

#include <SushiBLAS/blas/gemm_epilogue_binding.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        /** @brief Adds bias[col] to value and writes the sum to aux[col]. */
        struct BiasSpill
        {
            /** @brief Applies the epilogue to one element. */
            float operator()(float value, std::int64_t, std::int64_t col, const float* bias,
                             float* aux) const
            {
                aux[col] = value + bias[col];
                return aux[col];
            }
        };

        TEST(Small_GemmEpilogueBinding, AReadAndAWriteResolveToTheTableOfTheRun)
        {
            std::array<float, 4> bias{1.0f, 2.0f, 3.0f, 4.0f};
            std::array<float, 4> aux{};
            void* table[2] = {aux.data(), bias.data()};
            const Dispatch::BoundGemmEpilogue<BiasSpill, Dispatch::Detail::EpilogueRead,
                                              Dispatch::Detail::EpilogueWrite>
                bound(BiasSpill{}, {OperandBinding{1, sizeof(float)}, OperandBinding{0, 0}});

            const float result =
                bound.resolve(SushiRuntime::BoundOperands::of_bytes(table, 2))(10.0f, 0, 2);

            EXPECT_EQ(result, 14.0f);
            EXPECT_EQ(aux[2], 14.0f);
        }

        TEST(Small_GemmEpilogueBinding, BareIdentityEpilogueResolvesUnwrapped)
        {
            const Dispatch::BoundGemmEpilogue<Kernels::GemmIdentityEpilogue> bound(
                Kernels::GemmIdentityEpilogue{}, std::array<OperandBinding, 0>{});
            const auto& resolved = bound.resolve(SushiRuntime::BoundOperands{});

            static_assert(std::is_same_v<std::decay_t<decltype(resolved)>,
                                         Kernels::GemmIdentityEpilogue>);
            EXPECT_EQ(resolved(7.5f, 0, 0), 7.5f);
        }
    } // namespace Test
} // namespace SushiBLAS
