/**************************************************************************/
/* test_gemm_part_parameters.cpp                                          */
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
 * @file test_gemm_part_parameters.cpp
 * @brief Tests that a GEMM part survives its packing into a split's parameters, and which GEMMs do not fit.
 * @author Mustafa Garip
 */

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/blas/gemm_part_parameters.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Adds a stated bias, the state of an epilogue a part carries. */
            struct BiasEpilogue
            {
                float bias; /**< The addend. */
            };

            /** @brief Holds no state, so a part carries none of its bytes. */
            struct EmptyEpilogue
            {
            };

            /** @brief Returns a transposed column-major part with A in slot 4 at element 6. */
            [[nodiscard]] Dispatch::GemmPart<double, BiasEpilogue> sample_part()
            {
                return Dispatch::GemmPart<double, BiasEpilogue>{
                    5, 7, 3, 9, 11, 13, Core::Layout::ColumnMajor, Core::Transpose::Trans,
                    Core::Transpose::ConjTrans,
                    Dispatch::GemmBindings{OperandBinding{4, 6 * sizeof(double)}, OperandBinding{1, 0},
                                           OperandBinding{2, 8 * sizeof(double)}},
                    0.5, -2.0, BiasEpilogue{3.0f}};
            }
        } // namespace

        /** @brief Tests that every field of a part reads back as it was packed. */
        TEST(Small_GemmPartParameters, APartReadsBackAsItWasPacked)
        {
            const std::vector<std::uint64_t> words = *Dispatch::gemm_part_parameters(sample_part());

            const Dispatch::GemmPart<double, BiasEpilogue> read = Dispatch::read_gemm_part<double, BiasEpilogue>(
                SushiRuntime::span<const std::uint64_t>(words.data(), words.size()));

            EXPECT_EQ(read.m, int64_t{5});
            EXPECT_EQ(read.n, int64_t{7});
            EXPECT_EQ(read.k, int64_t{3});
            EXPECT_EQ(read.ldc, int64_t{13});
            EXPECT_EQ(read.layout, Core::Layout::ColumnMajor);
            EXPECT_EQ(read.trans_a, Core::Transpose::Trans);
            EXPECT_EQ(read.trans_b, Core::Transpose::ConjTrans);
            EXPECT_EQ(read.bindings.a.slot, std::size_t{4});
            EXPECT_EQ(read.bindings.a.byte_offset, std::size_t{6 * sizeof(double)});
            EXPECT_EQ(read.bindings.c.byte_offset, std::size_t{8 * sizeof(double)});
            EXPECT_EQ(read.alpha, 0.5);
            EXPECT_EQ(read.beta, -2.0);
            EXPECT_EQ(read.epilogue.bias, 3.0f);
        }

        /** @brief Tests that the batch and the batch strides of a batched part read back as they were packed. */
        TEST(Small_GemmPartParameters, ABatchedPartReadsBackItsBatch)
        {
            Dispatch::GemmPart<float, EmptyEpilogue> part{
                5, 7, 3, 9, 11, 13, Core::Layout::RowMajor, Core::Transpose::NoTrans,
                Core::Transpose::NoTrans,
                Dispatch::GemmBindings{OperandBinding{0, 0}, OperandBinding{1, 0}, OperandBinding{2, 0}},
                1.0f, 0.0f, EmptyEpilogue{}};
            part.batch = 4;
            part.stride_a = 40;
            part.stride_b = 0;
            part.stride_c = 60;
            const std::vector<std::uint64_t> words = *Dispatch::gemm_part_parameters(part);

            const Dispatch::GemmPart<float, EmptyEpilogue> read = Dispatch::read_gemm_part<float, EmptyEpilogue>(
                SushiRuntime::span<const std::uint64_t>(words.data(), words.size()));

            EXPECT_EQ(read.batch, int64_t{4});
            EXPECT_EQ(read.stride_a, int64_t{40});
            EXPECT_EQ(read.stride_b, int64_t{0});
            EXPECT_EQ(read.stride_c, int64_t{60});
            EXPECT_EQ(read.alpha, 1.0f);
            EXPECT_EQ(read.beta, 0.0f);
        }

        /** @brief Tests that a bound epilogue reads back the slot and offset of each tensor and its functor. */
        TEST(Small_GemmPartParameters, ABoundEpilogueReadsBackItsBindings)
        {
            using Bound = Dispatch::BoundGemmEpilogue<BiasEpilogue, Dispatch::Detail::EpilogueRead>;
            const Dispatch::GemmPart<float, Bound> part{
                5, 7, 3, 9, 11, 13, Core::Layout::RowMajor, Core::Transpose::NoTrans,
                Core::Transpose::NoTrans,
                Dispatch::GemmBindings{OperandBinding{0, 0}, OperandBinding{1, 0}, OperandBinding{2, 0}},
                1.0f, 0.0f, Bound(BiasEpilogue{2.5f}, {OperandBinding{3, 5 * sizeof(float)}})};
            const std::vector<std::uint64_t> words = *Dispatch::gemm_part_parameters(part);

            const Dispatch::GemmPart<float, Bound> read = Dispatch::read_gemm_part<float, Bound>(
                SushiRuntime::span<const std::uint64_t>(words.data(), words.size()));

            EXPECT_EQ(read.epilogue.bindings()[0].slot, std::size_t{3});
            EXPECT_EQ(read.epilogue.bindings()[0].byte_offset, std::size_t{5 * sizeof(float)});
            EXPECT_EQ(read.epilogue.functor().bias, 2.5f);
        }

        /** @brief Tests that an extent of 2^32 does not fit. */
        TEST(Small_GemmPartParameters, AnExtentOfTwoToThe32DoesNotFit)
        {
            Dispatch::GemmPart<double, BiasEpilogue> part = sample_part();
            part.m = int64_t{1} << 32;

            EXPECT_FALSE(Dispatch::gemm_part_parameters(part).has_value());
        }

        /** @brief Tests that an operand past slot 255 does not fit. */
        TEST(Small_GemmPartParameters, AnOperandPastSlot255DoesNotFit)
        {
            Dispatch::GemmPart<double, BiasEpilogue> part = sample_part();
            part.bindings.b.slot = 256;

            EXPECT_FALSE(Dispatch::gemm_part_parameters(part).has_value());
        }

        /** @brief Tests that an operand that starts between two elements does not fit. */
        TEST(Small_GemmPartParameters, AnOperandBetweenTwoElementsDoesNotFit)
        {
            Dispatch::GemmPart<double, BiasEpilogue> part = sample_part();
            part.bindings.b.byte_offset = 4;

            EXPECT_FALSE(Dispatch::gemm_part_parameters(part).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
