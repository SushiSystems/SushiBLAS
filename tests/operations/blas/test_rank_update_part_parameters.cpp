/**************************************************************************/
/* test_rank_update_part_parameters.cpp                                   */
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
 * @file test_rank_update_part_parameters.cpp
 * @brief Tests that a rank update part survives its packing into a split's parameters, and which updates do not fit.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/engine/part_parameters.hpp>
#include <SushiBLAS/blas/rank_update_part_parameters.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a column-major general part with A in slot 4 at element 6. */
            template<typename T>
            [[nodiscard]] Dispatch::RankUpdatePart<T, T, Dispatch::GeneralUpdateShape> sample_part()
            {
                Dispatch::RankUpdatePart<T, T, Dispatch::GeneralUpdateShape> part;
                part.geometry.m = 5;
                part.geometry.n = 7;
                part.geometry.lda = 9;
                part.geometry.incx = 2;
                part.geometry.incy = 3;
                part.geometry.layout = Core::Layout::ColumnMajor;
                part.geometry.a = OperandBinding{4, 6 * sizeof(T)};
                part.geometry.x = OperandBinding{1, 0};
                part.geometry.y = OperandBinding{2, 8 * sizeof(T)};
                part.alpha = T(0.5);
                return part;
            }

            /** @brief Returns the part words name. */
            template<typename T, typename Scalar, typename Shape>
            [[nodiscard]] Dispatch::RankUpdatePart<T, Scalar, Shape> read_back(const std::vector<std::uint64_t>& words)
            {
                return Dispatch::read_rank_update_part<T, Scalar, Shape>(
                    SushiRuntime::span<const std::uint64_t>(words.data(), words.size()));
            }
        } // namespace

        /** @brief Tests that every field of a general part reads back as it was packed. */
        TEST(Small_RankUpdatePartParameters, AGeneralPartReadsBackAsItWasPacked)
        {
            const std::vector<std::uint64_t> words =
                *Dispatch::rank_update_part_parameters(sample_part<double>());

            const auto read = read_back<double, double, Dispatch::GeneralUpdateShape>(words);

            EXPECT_EQ(read.geometry.m, int64_t{5});
            EXPECT_EQ(read.geometry.n, int64_t{7});
            EXPECT_EQ(read.geometry.lda, int64_t{9});
            EXPECT_EQ(read.geometry.incx, int64_t{2});
            EXPECT_EQ(read.geometry.incy, int64_t{3});
            EXPECT_EQ(read.geometry.layout, Core::Layout::ColumnMajor);
            EXPECT_EQ(read.geometry.a.slot, std::size_t{4});
            EXPECT_EQ(read.geometry.a.byte_offset, std::size_t{6 * sizeof(double)});
            EXPECT_EQ(read.geometry.y.byte_offset, std::size_t{8 * sizeof(double)});
            EXPECT_EQ(read.alpha, 0.5);
        }

        /** @brief Tests that a HER part of complex doubles reads back its triangle and its real alpha. */
        TEST(Small_RankUpdatePartParameters, AHermitianPartReadsBackItsTriangleAndRealAlpha)
        {
            using C = std::complex<double>;
            Dispatch::RankUpdatePart<C, double, Dispatch::TriangleUpdateShape> part;
            part.geometry = sample_part<C>().geometry;
            part.shape.uplo = Core::Uplo::Lower;
            part.alpha = -1.5;

            const std::vector<std::uint64_t> words = *Dispatch::rank_update_part_parameters(part);

            const auto read = read_back<C, double, Dispatch::TriangleUpdateShape>(words);
            EXPECT_EQ(read.shape.uplo, Core::Uplo::Lower);
            EXPECT_EQ(read.alpha, -1.5);
            EXPECT_EQ(read.geometry.y.slot, std::size_t{2});
        }

        /**
         * @brief Tests that a part fits exactly when its bits fit the runtime's cap: a triangle
         *        part of complex doubles needs 1 + 5 * 32 + 8 + 3 * 40 + 128 bits.
         */
        TEST(Small_RankUpdatePartParameters, ATriangleComplexDoublePartFitsOnlyUnderTheCap)
        {
            using C = std::complex<double>;
            constexpr std::size_t K_BITS = 1 + 5 * 32 + 8 + 3 * 40 + 128;
            Dispatch::RankUpdatePart<C, C, Dispatch::TriangleUpdateShape> part;
            part.geometry = sample_part<C>().geometry;

            EXPECT_EQ(Dispatch::rank_update_part_parameters(part).has_value(),
                      K_BITS <= K_PART_PARAMETER_BITS);
        }

        /** @brief Tests that an extent of 2^32 does not fit. */
        TEST(Small_RankUpdatePartParameters, AnExtentOfTwoToThe32DoesNotFit)
        {
            auto part = sample_part<double>();
            part.geometry.m = int64_t{1} << 32;

            EXPECT_FALSE(Dispatch::rank_update_part_parameters(part).has_value());
        }

        /** @brief Tests that an operand that starts between two elements does not fit. */
        TEST(Small_RankUpdatePartParameters, AnOperandBetweenTwoElementsDoesNotFit)
        {
            auto part = sample_part<double>();
            part.geometry.x.byte_offset = 4;

            EXPECT_FALSE(Dispatch::rank_update_part_parameters(part).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
