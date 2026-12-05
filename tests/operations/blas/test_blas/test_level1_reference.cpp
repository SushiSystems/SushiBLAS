/**************************************************************************/
/* test_level1_reference.cpp                                              */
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
 * @file test_level1_reference.cpp
 * @brief Tests the BLAS Level 1 reference kernels against hand-computed results.
 * @author Mustafa Garip
 */

#include <cmath>
#include <string>
#include <vector>
#include <cstddef>
#include <cstdint>
#include <iterator>

#include <gtest/gtest.h>

#include <SushiBLAS/blas_kernels/reference/level1/level1.hpp>
#include <SushiBLAS/blas_kernels/reference/level1/rotg.hpp>

#include "tolerance.hpp"
#include "rotg_table.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Tests that the reference rot turns each pair by the cosine 0.6 and the sine 0.8,
         *        a rotation no other test uses.
         *
         * The expected pairs are worked out by hand; each is within three FLOAT32 roundings of
         * |c| * |x| + |s| * |y|, the terms that form it.
         */
        TEST(Small_Level1Reference, RotAppliesThePlaneRotation)
        {
            constexpr double K_COSINE = 0.6;
            constexpr double K_SINE = 0.8;
            constexpr std::size_t K_ROUNDINGS = 3;

            std::vector<float> x = {1.0f, 2.0f};
            std::vector<float> y = {3.0f, 4.0f};
            const std::vector<double> want_x = {3.0, 4.4};
            const std::vector<double> want_y = {1.0, 0.8};

            Kernels::Reference::rot<float>(2, x.data(), 1, y.data(), 1, static_cast<float>(K_COSINE),
                                           static_cast<float>(K_SINE));

            for (std::size_t i = 0; i < x.size(); ++i)
            {
                const double magnitude = K_COSINE * std::abs(want_x[i]) + K_SINE * std::abs(want_y[i]);
                const double bound = static_cast<double>(K_ROUNDINGS) *
                                     TestSupport::unit_roundoff<float>() * (magnitude + 4.0);

                EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_error(x[i], want_x[i], bound)))
                    << "x[" << i << "]";
                EXPECT_TRUE(TestSupport::is_within(TestSupport::measure_error(y[i], want_y[i], bound)))
                    << "y[" << i << "]";
            }
        }

        namespace
        {
            /**
             * @brief Runs rows 2 to 7 of the real rotation table of the design on the reference
             *        ROTG of one precision.
             * @tparam T The precision of the rotation.
             */
            template<typename T>
            class ReferenceRotgTable : public ::testing::TestWithParam<std::size_t>
            {
                protected:
                    /** @brief Expects ROTG of the row to produce r, z, c and s of the table. */
                    void expect_row_matches()
                    {
                        const RotgTable::RealRotationRow& row = RotgTable::K_REAL_ROWS[GetParam()];
                        const RotgTable::Expected expected = RotgTable::expected_of<T>(row);

                        T a = static_cast<T>(row.a);
                        T b = static_cast<T>(row.b);
                        T c = T(0);
                        T s = T(0);
                        Kernels::Reference::rotg<T>(&a, &b, &c, &s);

                        EXPECT_EQ(static_cast<double>(a), expected.r);
                        EXPECT_EQ(static_cast<double>(b), expected.z);
                        EXPECT_EQ(static_cast<double>(c), expected.c);
                        EXPECT_EQ(static_cast<double>(s), expected.s);
                    }
            };

            /** @brief Names a row of the table by its number in the design, from 1. */
            std::string table_row_name(const ::testing::TestParamInfo<std::size_t>& info)
            {
                return "row" + std::to_string(static_cast<std::size_t>(info.param + 1));
            }
        } // namespace

        /** @brief Runs the table rows on the FLOAT32 reference ROTG. */
        class Small_ReferenceRotgSingle : public ReferenceRotgTable<float>
        {

        };

        /** @brief Runs the table rows on the FLOAT64 reference ROTG. */
        class Small_ReferenceRotgDouble : public ReferenceRotgTable<double>
        {

        };

        /** @brief Tests the FLOAT32 reference ROTG against a row of the design table. */
        TEST_P(Small_ReferenceRotgSingle, TheRotationMatchesTheTableRow)
        {
            expect_row_matches();
        }

        /** @brief Tests the FLOAT64 reference ROTG against a row of the design table. */
        TEST_P(Small_ReferenceRotgDouble, TheRotationMatchesTheTableRow)
        {
            expect_row_matches();
        }

        INSTANTIATE_TEST_SUITE_P(
            , Small_ReferenceRotgSingle,
            ::testing::Range<std::size_t>(1, std::size(RotgTable::K_REAL_ROWS)), table_row_name);
        INSTANTIATE_TEST_SUITE_P(
            , Small_ReferenceRotgDouble,
            ::testing::Range<std::size_t>(1, std::size(RotgTable::K_REAL_ROWS)), table_row_name);
    } // namespace Test
} // namespace SushiBLAS
