/**************************************************************************/
/* test_row_product_part_parameters.cpp                                   */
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
 * @file test_row_product_part_parameters.cpp
 * @brief Tests that a row product part survives its packing into a split's parameters, and which products do not fit.
 * @author Mustafa Garip
 */

#include <complex>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>
#include <SushiRuntime/core/span.hpp>

#include <SushiBLAS/engine/part_parameters.hpp>
#include <SushiBLAS/blas/row_product_part_parameters.hpp>

namespace SushiBLAS
{
    namespace Test
    {
        namespace
        {
            /** @brief Returns a transposed column-major band part with A in slot 4 at element 6. */
            template<typename T>
            [[nodiscard]] Dispatch::RowProductPart<T, Dispatch::BandRowShape> sample_part()
            {
                Dispatch::RowProductPart<T, Dispatch::BandRowShape> part;
                part.geometry.m = 5;
                part.geometry.n = 7;
                part.geometry.lda = 9;
                part.shape.lower = 2;
                part.shape.upper = 3;
                part.geometry.incx = 2;
                part.geometry.incy = 3;
                part.geometry.layout = Core::Layout::ColumnMajor;
                part.geometry.trans = Core::Transpose::ConjTrans;
                part.geometry.a = OperandBinding{4, 6 * sizeof(T)};
                part.geometry.x = OperandBinding{1, 0};
                part.geometry.y = OperandBinding{2, 8 * sizeof(T)};
                part.alpha = T(0.5);
                part.beta = T(-2.0);
                return part;
            }

            /** @brief Returns the part words name. */
            template<typename T, typename Shape>
            [[nodiscard]] Dispatch::RowProductPart<T, Shape> read_back(const std::vector<std::uint64_t>& words)
            {
                return Dispatch::read_row_product_part<T, Shape>(
                    SushiRuntime::span<const std::uint64_t>(words.data(), words.size()));
            }
        } // namespace

        /** @brief Tests that every field of a band part reads back as it was packed. */
        TEST(Small_RowProductPartParameters, ABandPartReadsBackAsItWasPacked)
        {
            const std::vector<std::uint64_t> words =
                *Dispatch::row_product_part_parameters(sample_part<double>());

            const auto read = read_back<double, Dispatch::BandRowShape>(words);

            EXPECT_EQ(read.geometry.m, int64_t{5});
            EXPECT_EQ(read.geometry.n, int64_t{7});
            EXPECT_EQ(read.geometry.lda, int64_t{9});
            EXPECT_EQ(read.shape.lower, int64_t{2});
            EXPECT_EQ(read.shape.upper, int64_t{3});
            EXPECT_EQ(read.geometry.incx, int64_t{2});
            EXPECT_EQ(read.geometry.incy, int64_t{3});
            EXPECT_EQ(read.geometry.layout, Core::Layout::ColumnMajor);
            EXPECT_EQ(read.geometry.trans, Core::Transpose::ConjTrans);
            EXPECT_EQ(read.geometry.a.slot, std::size_t{4});
            EXPECT_EQ(read.geometry.a.byte_offset, std::size_t{6 * sizeof(double)});
            EXPECT_EQ(read.geometry.y.byte_offset, std::size_t{8 * sizeof(double)});
            EXPECT_EQ(read.alpha, 0.5);
            EXPECT_EQ(read.beta, -2.0);
        }

        /** @brief Tests that a dense part of complex floats reads back and packs no band widths. */
        TEST(Small_RowProductPartParameters, ADenseComplexFloatPartReadsBack)
        {
            using C = std::complex<float>;
            Dispatch::RowProductPart<C, Dispatch::DenseRowShape> part;
            part.geometry = sample_part<C>().geometry;
            part.alpha = C(0.5f);
            part.beta = C(-2.0f);

            const std::vector<std::uint64_t> words = *Dispatch::row_product_part_parameters(part);

            const auto read = read_back<C, Dispatch::DenseRowShape>(words);
            EXPECT_EQ(read.geometry.y.slot, std::size_t{2});
            EXPECT_EQ(read.alpha, C(0.5f));
            EXPECT_EQ(read.beta, C(-2.0f));
        }

        /**
         * @brief Tests that a part fits exactly when its bits fit the runtime's cap: a band part of
         *        complex doubles needs 1 + 8 + 7 * 32 + 3 * 40 + 256 bits.
         */
        TEST(Small_RowProductPartParameters, ABandComplexDoublePartFitsOnlyUnderTheCap)
        {
            using C = std::complex<double>;
            constexpr std::size_t K_BITS = 1 + 8 + 7 * 32 + 3 * 40 + 256;

            EXPECT_EQ(Dispatch::row_product_part_parameters(sample_part<C>()).has_value(),
                      K_BITS <= K_PART_PARAMETER_BITS);
        }

        /** @brief Tests that an extent of 2^32 does not fit. */
        TEST(Small_RowProductPartParameters, AnExtentOfTwoToThe32DoesNotFit)
        {
            auto part = sample_part<double>();
            part.geometry.m = int64_t{1} << 32;

            EXPECT_FALSE(Dispatch::row_product_part_parameters(part).has_value());
        }

        /** @brief Tests that a negative increment does not fit. */
        TEST(Small_RowProductPartParameters, ANegativeIncrementDoesNotFit)
        {
            auto part = sample_part<double>();
            part.geometry.incy = -1;

            EXPECT_FALSE(Dispatch::row_product_part_parameters(part).has_value());
        }

        /** @brief Tests that a mirrored part reads back its stored triangle. */
        TEST(Small_RowProductPartParameters, AMirroredPartReadsBackItsTriangle)
        {
            Dispatch::RowProductPart<double, Dispatch::MirroredRowShape> part;
            part.geometry = sample_part<double>().geometry;
            part.shape.uplo = Core::Uplo::Lower;

            const std::vector<std::uint64_t> words = *Dispatch::row_product_part_parameters(part);

            const auto read = read_back<double, Dispatch::MirroredRowShape>(words);
            EXPECT_EQ(read.shape.uplo, Core::Uplo::Lower);
            EXPECT_EQ(read.geometry.y.slot, std::size_t{2});
        }

        /** @brief Tests that a mirrored band part reads back its triangle and off-diagonals. */
        TEST(Small_RowProductPartParameters, AMirroredBandPartReadsBackItsTriangleAndWidth)
        {
            Dispatch::RowProductPart<float, Dispatch::MirroredBandRowShape> part;
            part.geometry = sample_part<float>().geometry;
            part.shape.uplo = Core::Uplo::Upper;
            part.shape.k = 4;

            const std::vector<std::uint64_t> words = *Dispatch::row_product_part_parameters(part);

            const auto read = read_back<float, Dispatch::MirroredBandRowShape>(words);
            EXPECT_EQ(read.shape.uplo, Core::Uplo::Upper);
            EXPECT_EQ(read.shape.k, int64_t{4});
            EXPECT_EQ(read.geometry.a.byte_offset, std::size_t{6 * sizeof(float)});
        }

        /** @brief Tests that an operand that starts between two elements does not fit. */
        TEST(Small_RowProductPartParameters, AnOperandBetweenTwoElementsDoesNotFit)
        {
            auto part = sample_part<double>();
            part.geometry.x.byte_offset = 4;

            EXPECT_FALSE(Dispatch::row_product_part_parameters(part).has_value());
        }
    } // namespace Test
} // namespace SushiBLAS
