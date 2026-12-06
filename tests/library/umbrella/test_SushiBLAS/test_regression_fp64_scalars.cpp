/**************************************************************************/
/* test_regression_fp64_scalars.cpp                                       */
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
 * @file test_regression_fp64_scalars.cpp
 * @brief Tests that fp64 AXPY and SCAL keep their scalar at fp64, compared to the double ulp.
 * @author Mustafa Garip
 * @see tests/library/umbrella/README.md
 */


#include <SushiBLAS/blas/blas.hpp>

#include "sentinel_fixture.hpp"

namespace SushiBLAS
{
    namespace Test
    {
        /**
         * @brief Tests that fp64 AXPY applies its scalar at fp64 precision.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_Sentinel, Fp64AxpyIsNotNarrowedToFloat)
        {
            ASSERT_EQ(1.0, static_cast<double>(static_cast<float>(K_WIDE_ALPHA)))
                << "the test's premise: this alpha is not representable in float.";
            auto x = double_scalar(1.0);
            auto y = double_scalar(0.0);

            SushiBLAS::BLASOps(recorder()).axpy(K_WIDE_ALPHA, x, y);
            recording->run().value();

            const double got = double_of(y);
            EXPECT_DOUBLE_EQ(K_WIDE_ALPHA, got)
                << "an fp64 AXPY must apply alpha at fp64 precision.";
            EXPECT_NE(1.0, got)
                << "alpha was rounded through float somewhere on the way to the kernel.";
        }

        /**
         * @brief Tests that fp64 SCAL applies its scalar at fp64 precision.
         * @see tests/library/umbrella/README.md
         */
        TEST_F(Medium_Sentinel, Fp64ScalIsNotNarrowedToFloat)
        {
            ASSERT_EQ(1.0, static_cast<double>(static_cast<float>(K_WIDE_ALPHA)))
                << "the test's premise: this alpha is not representable in float.";
            auto x = double_scalar(1.0);

            SushiBLAS::BLASOps(recorder()).scal(K_WIDE_ALPHA, x);
            recording->run().value();

            const double got = double_of(x);
            EXPECT_DOUBLE_EQ(K_WIDE_ALPHA, got) << "an fp64 SCAL must apply alpha at fp64 precision.";
            EXPECT_NE(1.0, got)
                << "alpha was rounded through float somewhere on the way to the kernel.";
        }
    } // namespace Test
} // namespace SushiBLAS
